"""Loopback-only Aegis API. Run with a single Uvicorn worker."""
import asyncio
import re
import sqlite3
import psycopg
import threading
import time

import psutil
from contextlib import asynccontextmanager
from itertools import islice
from typing import Annotated, Literal

from fastapi import FastAPI, HTTPException, Query, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field
from starlette.concurrency import run_in_threadpool
from starlette.middleware.trustedhost import TrustedHostMiddleware

from src.ingestion.telemetry_collector import TelemetryCollector
from src.api.records import Acknowledgements, batch, incidents, latest_record, records
from src.streaming.kafka import brokers, TOPICS
from src.api.replays import ROOT, ReplayRequest, Replays, read_json
from src.mlops.registry import inventory
from src.mlops.monitor import monitor
from src.inference.model_registry_v2 import ModelRegistryV2
from src.persistence.investigation_store import InvestigationStore, SAFETY, VALID_TRANSITIONS, TERMINAL_STATES

Limit = Annotated[int, Query(ge=1, le=200)]
Run = Annotated[str, Query(pattern="^[0-9a-f]{8}$")]


class Acknowledge(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    operator: str = Field(min_length=1, max_length=80)


def same_origin(request):
    origin = request.headers.get("origin")
    return not origin or origin == "http://" + request.headers["host"]


def create_app(*, store=None, replays=None, registry_factory=ModelRegistryV2, inventory_factory=None):
    runs = replays or Replays()
    sampler_lock = threading.Lock()
    sampler = snapshot = None
    sampled_at = 0.0

    @asynccontextmanager
    async def lifespan(app):
        nonlocal store
        store = store or InvestigationStore()
        app.state.acks = Acknowledgements(store.database)
        try:
            yield
        finally:
            await run_in_threadpool(runs.close)

    app = FastAPI(title="Aegis AI", version="1.0", lifespan=lifespan,
                  description="Experimental local replay and human investigation review.")
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost", "[::1]"])

    @app.middleware("http")
    async def local_only(request: Request, call_next):
        if not same_origin(request):
            return JSONResponse({"detail": "Cross-origin requests disabled"}, status_code=403)
        return await call_next(request)

    @app.exception_handler(OSError)
    async def artifact_failure(request, error):
        return JSONResponse({"detail": "Local artifact unavailable"}, status_code=503)

    @app.exception_handler(psycopg.Error)
    @app.exception_handler(sqlite3.Error)
    async def database_failure(request, error):
        return JSONResponse({"detail": "Storage unavailable"}, status_code=503)

    def metadata():
        try:
            return {**registry_factory().metadata(), **SAFETY}
        except (OSError, RuntimeError, ValueError, KeyError, TypeError) as error:
            raise HTTPException(503, "Model configuration unavailable") from error

    @app.get("/health/live")
    def live():
        return {"status": "alive"}

    @app.get("/health/ready")
    def ready():
        if not store.database.health()["healthy"]:
            raise HTTPException(503, "Database integrity check failed")
        return {"status": "ready", "database": store.database.backend, "config_id": metadata()["config_id"], **SAFETY}

    @app.get("/api/v1/model")
    def model():
        return metadata()

    @app.get("/api/v1/models/releases")
    def release_inventory():
        try:
            return (inventory_factory or inventory)(runs.root)
        except (ValueError, TypeError, KeyError, OSError, RuntimeError) as error:
            raise HTTPException(503, "Model inventory verification failed") from error

    @app.get("/api/v1/replays/{run_id}/monitoring")
    def monitoring(run_id: str):
        path = runs.folder(run_id)
        info = read_json(path / "model_metadata.json") or {}
        return monitor(records(path / "predictions.jsonl"), info)

    @app.get("/api/v1/status")
    def system_status():
        return {"operating_mode": "experimental", **SAFETY, "active_run_id": runs.active(),
                "investigations": store.summary()}

    @app.get("/api/v1/streaming")
    def streaming():
        return {"kafka_configured": bool(brokers()), "topics": TOPICS,
                "database": store.database.backend, **SAFETY}

    @app.post("/api/v1/replays", status_code=202)
    def start(body: ReplayRequest):
        return runs.start(body, metadata()["supported_machines"])

    @app.get("/api/v1/replays")
    def history(limit: Limit = 25, offset: int = Query(0, ge=0)):
        folders = sorted((p for p in runs.directory.glob("*") if p.is_dir()
                          and not p.is_symlink() and re.fullmatch("[0-9a-f]{8}", p.name)),
                         key=lambda p: p.stat().st_mtime, reverse=True)
        return [runs.describe(p.name) for p in folders[offset:offset+limit]]

    @app.get("/api/v1/replays/{run_id}")
    def replay(run_id: str):
        return runs.describe(run_id)

    @app.post("/api/v1/replays/{run_id}/stop", status_code=202)
    def stop(run_id: str):
        return runs.stop(run_id)

    @app.get("/api/v1/telemetry")
    def telemetry(run_id: Run, after_step: int = Query(-1, ge=-1), limit: Limit = 100):
        rows = records(runs.folder(run_id) / "predictions.jsonl")
        return list(islice(({**r, **SAFETY} for r in rows if r["time_step"] > after_step), limit))

    @app.get("/api/v1/telemetry/latest")
    def latest(run_id: Run):
        last = latest_record(runs.folder(run_id) / "predictions.jsonl")
        if last is None:
            raise HTTPException(404, "No observations available")
        return {**last, **SAFETY}

    @app.get("/api/v1/telemetry/host")
    def host():
        """Local system sample only. No inference or telemetry file writes."""
        nonlocal sampler, snapshot, sampled_at
        with sampler_lock:
            now = time.monotonic()
            if snapshot is None or now - sampled_at >= 1:
                try:
                    sampler = sampler or TelemetryCollector()
                    snapshot = sampler.collect_metrics()
                except (OSError, psutil.Error, AttributeError) as error:
                    raise HTTPException(503, "Host metrics unavailable") from error
                sampled_at = now
            return {"source": "psutil", "metrics": snapshot, "inference_enabled": False, **SAFETY}

    @app.get("/api/v1/incidents")
    def list_incidents(run_id: Run, status: Literal["open", "closed"] | None = None,
                       limit: Limit = 50, offset: int = Query(0, ge=0)):
        items = incidents(runs.folder(run_id))
        acks = app.state.acks.for_run(run_id)
        selected = ({**row, "acknowledgement": acks.get(key)} for key, row in reversed(items.items())
                    if status is None or status == row["status"])
        return list(islice(selected, offset, offset + limit))

    def find_incident(run_id, incident_id):
        item = incidents(runs.folder(run_id)).get(incident_id)
        if not item:
            raise HTTPException(404, "Unknown incident")
        return item

    @app.get("/api/v1/incidents/{incident_id}")
    def incident(incident_id: str, run_id: Run):
        item = find_incident(run_id, incident_id)
        return {**item, "acknowledgement": app.state.acks.for_run(run_id).get(incident_id)}

    @app.post("/api/v1/incidents/{incident_id}/acknowledge")
    def acknowledge(incident_id: str, run_id: Run, body: Acknowledge):
        find_incident(run_id, incident_id)
        return {**app.state.acks.record(run_id, incident_id, body.operator), **SAFETY}

    def investigation(incident_id):
        item = store.get(incident_id)
        if not item:
            raise HTTPException(404, "Unknown investigation")
        return item

    @app.get("/api/v1/investigations")
    def investigations(run_id: str | None = Query(None, pattern="^[0-9a-f]{8}$"),
                       status: str | None = None, limit: Limit = 50,
                       offset: int = Query(0, ge=0, le=1_000_000)):
        if status is not None and status not in {*VALID_TRANSITIONS, *TERMINAL_STATES}:
            raise HTTPException(422, "Unknown investigation status")
        return store.list(run_id=run_id, status=status, limit=limit, offset=offset, summaries=True)

    @app.get("/api/v1/replays/{run_id}/archived-reports")
    def archived(run_id: str):
        """Legacy file-backed reports are unverified and never modify SQLite."""
        runs.folder(run_id)
        root = runs.directory.parent / "investigations_v2" / run_id
        if not root.is_dir() or root.is_symlink():
            return []
        known = set(store.incident_ids(run_id))
        return [{"incident_id": d.name, "run_id": run_id, "validated": False, **SAFETY}
                for d in sorted(root.iterdir())
                if d.name not in known and re.fullmatch(r"[A-Za-z0-9_-]{1,128}", d.name)
                and not d.is_symlink() and (d / "incident_report.md").is_file()
                and not (d / "incident_report.md").is_symlink()]

    @app.get("/api/v1/replays/{run_id}/archived-reports/{incident_id}",
             response_class=PlainTextResponse)
    def archived_text(run_id: str, incident_id: str):
        if incident_id not in {record["incident_id"] for record in archived(run_id)}:
            raise HTTPException(404, "Unknown archived report")
        path = runs.directory.parent / "investigations_v2" / run_id / incident_id
        return ("Historical report. Unvalidated. Human review required.\n\n"
                + (path / "incident_report.md").read_text(encoding="utf-8"))

    @app.get("/api/v1/investigations/{incident_id}")
    def detail(incident_id: str):
        item = investigation(incident_id)
        result = item.pop("result") or {}
        item.pop("payload")
        item.pop("error")
        return {**item, "evidence": result.get("evidence"),
                "evidence_accepted": result.get("evidence_accepted")}

    @app.get("/api/v1/investigations/{incident_id}/events")
    def events(incident_id: str):
        investigation(incident_id)
        return [{**e, "details": {k: v for k, v in e["details"].items() if k != "error"}}
                for e in store.events(incident_id)]

    @app.get("/api/v1/investigations/{incident_id}/report", response_class=PlainTextResponse)
    def report(incident_id: str):
        item = investigation(incident_id)
        text = (item["result"] or {}).get("final_report")
        if item["status"] not in ("awaiting_human_review", "unresolved_requires_review") or not text:
            raise HTTPException(409, "Report unavailable")
        return PlainTextResponse(text, media_type="text/markdown",
                                 headers={"X-Content-Type-Options": "nosniff"})

    @app.websocket("/api/v1/ws/telemetry/{run_id}")
    async def stream(socket: WebSocket, run_id: str, after_step: int = Query(-1, ge=-1)):
        if not same_origin(socket):
            await socket.close(code=1008)
            return
        try:
            path = runs.folder(run_id) / "predictions.jsonl"
        except HTTPException:
            await socket.close(code=1008)
            return
        await socket.accept()
        offset = 0
        try:
            while True:
                # Sample process state first so final rows cannot race the exit.
                running = await run_in_threadpool(runs.active) == run_id
                rows, offset = await run_in_threadpool(batch, path, offset, 64)
                for row in rows:
                    if row["time_step"] > after_step:
                        await socket.send_json({"type": "telemetry", "run_id": run_id,
                                                "data": {**row, **SAFETY}})
                if len(rows) == 64:
                    continue
                if not running:
                    info = await run_in_threadpool(runs.describe, run_id)
                    await socket.send_json({"type": "end", "run_id": run_id, "status": info["status"]})
                    await socket.close()
                    return
                try:
                    message = await asyncio.wait_for(socket.receive(), timeout=0.2)
                    if message["type"] == "websocket.disconnect":
                        return
                except TimeoutError:
                    pass
        except WebSocketDisconnect:
            return
        except (HTTPException, OSError):
            await socket.close(code=1011)

    dashboard = ROOT / "dashboard/dist"
    if (dashboard / "index.html").is_file():
        app.mount("/dashboard", StaticFiles(directory=dashboard, html=True), name="dashboard")
    return app


app = create_app()
