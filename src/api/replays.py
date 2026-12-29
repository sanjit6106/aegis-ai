"""Single-process local supervision of the existing V2 CLI."""
import json
import os
import re
import signal
import subprocess
import sys
import threading
import uuid
from pathlib import Path

from fastapi import HTTPException
from pydantic import BaseModel, ConfigDict, Field

ROOT = Path(__file__).resolve().parents[2]


class ReplayRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    machine: str = "machine-1-8"
    start: int = Field(default=0, ge=0, le=1_000_000)
    limit: int = Field(default=500, ge=1, le=50_000)
    interval: float = Field(default=0.05, ge=0, le=10)
    max_investigations: int = Field(default=0, ge=0, le=5)


def read_json(path):
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise HTTPException(503, "Run artifact unavailable") from error


def write_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value), encoding="utf-8")
    temp.replace(path)


class Replays:
    def __init__(self, root=ROOT, launch=subprocess.Popen):
        self.root = root
        self.directory = root / "reports/runtime_v2"
        self.launch = launch
        self.lock = threading.RLock()
        self.process = None
        self.current = None
        self.stopping = False

    def folder(self, run_id):
        path = self.directory / run_id
        if not re.fullmatch("[0-9a-f]{8}", run_id) or path.is_symlink() or not path.is_dir():
            raise HTTPException(404, "Unknown replay")
        return path

    def active(self):
        with self.lock:
            if self.process is not None:
                code = self.process.poll()
                if code is not None:
                    path = self.directory / self.current / "exit.json"
                    write_json(path, {"code": code, "stop_requested": self.stopping})
                    self.current = self.process = None
            return self.current

    def describe(self, run_id):
        with self.lock:
            path = self.folder(run_id)
            if self.active() == run_id:
                status = "stopping" if self.stopping else "running"
                summary = None
            else:
                summary = read_json(path / "live_summary.json")
                exit_info = read_json(path / "exit.json")
                status = "unknown"
                if summary:
                    status = summary["status"]
                elif exit_info:
                    status = "interrupted" if exit_info["stop_requested"] else "failed"
            return {"run_id": run_id, "status": status, "summary": summary,
                    "request": read_json(path / "request.json")}

    def start(self, request, machines):
        if request.machine not in machines:
            raise HTTPException(422, "Unsupported machine")
        source = self.root / "data/raw/smd/test" / f"{request.machine}.txt"
        if not source.is_file():
            raise HTTPException(503, "SMD observations unavailable")
        with source.open("rb") as stream:
            if not any(i == request.start for i, _ in enumerate(stream)):
                raise HTTPException(422, "Start exceeds dataset")
        with self.lock:
            if self.active():
                raise HTTPException(409, "A replay is already running")
            run_id = uuid.uuid4().hex[:8]
            path = self.directory / run_id
            path.mkdir(parents=True, exist_ok=False)
            write_json(path / "request.json", request.model_dump())
            command = [sys.executable, "-u", "-m", "src.run_live_v2"]
            for key, value in request.model_dump().items():
                command.extend(["--" + key.replace("_", "-"), str(value)])
            try:
                with (path / "runner.log").open("wb") as output:
                    self.process = self.launch(
                        command, cwd=self.root, start_new_session=True,
                        stdin=subprocess.DEVNULL, stdout=output, stderr=subprocess.STDOUT,
                        env={**os.environ, "AEGIS_RESERVED_RUN_ID": run_id},
                    )
            except OSError as error:
                write_json(path / "exit.json", {"code": -1, "stop_requested": False})
                raise HTTPException(503, "Unable to launch replay") from error
            self.current, self.stopping = run_id, False
            return self.describe(run_id)

    def stop(self, run_id):
        with self.lock:
            self.folder(run_id)
            if self.active() != run_id:
                raise HTTPException(409, "Replay is not active")
            if not self.stopping:
                self.stopping = True
                self.process.send_signal(signal.SIGINT)
            return self.describe(run_id)

    def close(self):
        with self.lock:
            if not self.active():
                return
            process = self.process
            self.stop(self.current)
            try:
                process.wait(timeout=35)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)
            self.active()
