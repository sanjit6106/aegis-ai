from src.reliability.events import LifecycleLog
from src.reliability.shutdown import ShutdownController
import argparse
import os
import re

from src.persistence.investigation_store import InvestigationStore
import json
import time
import uuid

import numpy as np

from pathlib import Path

from src.ingestion.smd_loader import SMDLoader

from src.inference.model_registry_v2 import (
    ModelRegistryV2
)

from src.inference.engine_v2 import (
    InferenceEngineV2
)

from src.inference.incident_manager_v2 import (
    IncidentManagerV2
)

from src.inference.event_store import EventStore
from src.mlops.registry import register, release
from src.mlops.monitor import monitor
from src.streaming.kafka import Publisher, brokers, producer_for

from src.investigation.evidence_pipeline_v2 import (
    IncidentEvidencePipelineV2
)

from src.investigation.worker_v2 import InvestigationWorkerV2

from src.reliability.cancellable_executor import CancellableWorkflowExecutor


ROOT = Path(__file__).resolve().parents[1]


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--machine",
        default="machine-1-8"
    )

    parser.add_argument(
        "--start",
        type=int,
        default=0
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=500
    )

    parser.add_argument(
        "--interval",
        type=float,
        default=0.05
    )

    parser.add_argument(
        "--max-investigations",
        type=int,
        default=1
    )

    parser.add_argument(
        "--resume-investigations", metavar="RUN_ID",
        help="Recover expired claims and drain queued investigations for an existing run without replaying observations",
    )
    args = parser.parse_args()

    if (
        args.start < 0
        or args.limit < 1
        or args.interval < 0
        or args.max_investigations < 0
    ):
        parser.error("Invalid replay arguments")

    registry = ModelRegistryV2()

    if args.machine not in registry.supported_machines:
        parser.error("Unsupported machine")

    reference, observations, _ = SMDLoader(
        args.machine
    ).load()

    if args.start >= len(observations):
        parser.error("Start exceeds dataset")

    end = min(
        args.start + args.limit,
        len(observations)
    )

    reserved = os.environ.pop("AEGIS_RESERVED_RUN_ID", None)
    if reserved is not None and (args.resume_investigations or not re.fullmatch("[0-9a-f]{8}", reserved)):
        parser.error("Invalid reserved replay")
    run_id = args.resume_investigations or reserved or uuid.uuid4().hex[:8]
    shutdown = ShutdownController()
    durable_store = None
    if args.max_investigations > 0:
        durable_store = InvestigationStore()
    if args.resume_investigations is not None:
        if durable_store is None or not re.fullmatch("[0-9a-f]{8}", args.resume_investigations):
            parser.error("Resume requires a valid run ID and enabled investigations")
        ids = durable_store.incident_ids(run_id)
        if not ids or any(durable_store.get(i)["machine"] != args.machine for i in ids):
            parser.error("Unknown investigation run or machine mismatch")

    runtime_dir = (
        ROOT / "reports/runtime_v2" / run_id
    )

    investigation_dir = (
        ROOT
        / "reports/investigations_v2"
        / run_id
    )

    if reserved and (not (runtime_dir / "request.json").is_file()
                     or (runtime_dir / "model_metadata.json").exists()):
        parser.error("Replay directory is not reserved or was already used")

    runtime_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    investigation_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    engine = InferenceEngineV2(
        args.machine,
        reference,
        registry
    )

    manager = IncidentManagerV2(
        recovery_steps=5
    )

    store = EventStore(runtime_dir)

    worker = None

    if args.max_investigations > 0:

        # Separate detector instance avoids sharing
        # mutable streaming state with the worker.

        evidence_detector = registry.create_detector(
            args.machine
        )

        pipeline = IncidentEvidencePipelineV2(
            evidence_detector,
            reference
        )

    metadata = registry.metadata()

    metadata_path = runtime_dir / "model_metadata.json"
    if args.resume_investigations:
        saved = json.loads(metadata_path.read_text()) if metadata_path.exists() else {}
        release_id = saved.get("release_id")
        if release_id and release_id != release(args.machine, registry)["release_id"]:
            parser.error("Cannot resume with a different model release")
    else:
        release_id = register(ROOT, release(args.machine, registry))
        metadata.update(machine=args.machine, release_id=release_id, human_approval_required=True)
        metadata_path.write_text(json.dumps(metadata, indent=4))

    print("\n========== AEGIS AI V2 ==========")

    print("Run ID:", run_id)

    print("Machine:", args.machine)

    print("Mode: experimental")

    print("Early prediction: disabled")

    print("Deployment approved: False")

    print("Automatic remediation: False")

    if args.resume_investigations:
        print("Recovering expired claims and draining queued investigations")
    else:
        print("Replay range:", args.start, end)

    latencies = []

    processed = 0

    predictions = 0

    anomalies = 0

    submitted = 0

    skipped = 0

    status = "completed"

    log = LifecycleLog(runtime_dir / "lifecycle.jsonl", run_id)
    log.emit("resume_started" if args.resume_investigations else "replay_started")
    address = brokers()
    publisher = None
    kafka_status = {"enabled": bool(address)}
    start_time = time.perf_counter()

    try:

        if address:
            try:
                publisher = Publisher(runtime_dir, investigation_dir, producer_for(address)).start()
            except Exception as error:
                log.emit("publisher_unavailable", error=error)
                kafka_status.update(drained=False, failures=1, published=0,
                                    last_error=type(error).__name__)
        if durable_store is not None:
            worker = InvestigationWorkerV2(
                pipeline=pipeline,
                workflow=CancellableWorkflowExecutor(),
                output_dir=investigation_dir,
                max_queue_size=5,
                shutdown_timeout=30.0,
                store=durable_store, run_id=run_id,
                lease_seconds=float(os.getenv("AEGIS_LEASE_SECONDS", "60")),
                max_claims=int(os.getenv("AEGIS_MAX_CLAIMS", "3")),
            )

        # Replay earlier observations to reconstruct
        # detector state before the selected range.
        # Historical labels are never used.

        for step in range(0 if args.resume_investigations else args.start):

            engine.process(
                step,
                observations.iloc[step].to_numpy()
            )

        for step in range(end if args.resume_investigations else args.start, end):

            result = engine.process(
                step,
                observations.iloc[step].to_numpy()
            )

            processed += 1

            if result is None:
                continue

            predictions += 1

            latencies.append(
                result["inference_latency_ms"]
            )

            anomalies += int(
                result["is_anomaly"]
            )

            store.save_prediction(result)

            events = manager.process(result)

            for event in events:

                store.save_incident(event)

                if event["event"] != "incident_opened":
                    continue

                incident = event["incident"]
                log.emit("incident_opened", incident_id=incident["incident_id"])

                print(
                    f"\nIncident opened: "
                    f"{incident['incident_id']} "
                    f"at step {step}",
                    flush=True
                )

                if (
                    worker is not None
                    and submitted < args.max_investigations
                ):

                    outcome = worker.submit(
                        incident,
                        result,
                        engine.history()
                    )

                    if outcome == "queued":
                        submitted += 1
                    else:
                        skipped += 1

                    store.save_incident({
                        "event": "investigation_submission",
                        "incident_id": incident[
                            "incident_id"
                        ],
                        "submission_status": outcome
                    })

                else:

                    skipped += 1

                    store.save_incident({
                        "event": "investigation_skipped",
                        "incident_id": incident[
                            "incident_id"
                        ],
                        "reason": "investigation_budget"
                    })

            if predictions % 100 == 0:

                print(
                    f"Step: {step} | "
                    f"Score: {result['anomaly_score']:.4f} | "
                    f"Anomaly: {result['is_anomaly']}",
                    flush=True
                )

            if args.interval > 0:
                time.sleep(args.interval)

    except KeyboardInterrupt:

        status = "interrupted"

        print("\nReplay interrupted.")

    except Exception as error:

        log.emit("runtime_error", error=error)
        status = "failed"

        raise

    finally:

        streaming_duration = (
            time.perf_counter() - start_time
        )

        shutdown_result = shutdown.shutdown(
            worker,
            status
        )

        if shutdown_result["interrupted"] and status == "completed":

            status = "interrupted"

        if not shutdown_result["shutdown_successful"]:

            status = "shutdown_incomplete"

        if worker is not None:

            worker_stats = worker.summary()

        else:

            worker_stats = {
                "submitted": 0,
                "completed": 0,
                "failed": 0,
                "cancelled": 0,
                "timed_out": 0,
                "duplicates": 0,
                "queue_full": 0,
                "worker_state": "not_started",
                "active_incident_id": None,
                "pending_investigations": 0,
                "thread_alive": False
            }

        summary = {
            "run_id": run_id,
            "machine": args.machine,
            "status": status,
            "model_version": metadata.get("model_version", "2.0"),
            "release_id": release_id,
            "config_id": metadata["config_id"],
            "operating_mode": "experimental",
            "observations_processed": processed,
            "predictions_generated": predictions,
            "anomalous_observations": anomalies,
            "predictive_warnings": 0,
            "incidents_created": manager.incidents_created,
            "incidents_closed": manager.incidents_closed,
            "active_incident": manager.active_incident,
            "investigations_submitted": submitted,
            "investigations_skipped": skipped,
            "investigation_worker": worker_stats,
            "shutdown": shutdown_result,
            "mean_inference_latency_ms": (
                float(np.mean(latencies))
                if latencies
                else None
            ),
            "p95_inference_latency_ms": (
                float(np.percentile(latencies, 95))
                if latencies
                else None
            ),
            "streaming_duration_seconds": (
                streaming_duration
            ),
            "total_duration_seconds": (
                time.perf_counter() - start_time
            ),
            "human_approval_required": True,
            "early_prediction_enabled": False,
            "deployment_approved": False,
            "automatic_remediation_allowed": False
        }

        summary_name = "live_summary.json"
        if args.resume_investigations:
            summary_name = f"resume_{uuid.uuid4().hex[:8]}.json"
            summary["unresolved_claims"] = durable_store.active_count(run_id)
            if summary["unresolved_claims"] and status == "completed":
                summary["status"] = "claims_outstanding"
        if not args.resume_investigations:
            try:
                if store.prediction_path.exists():
                    with store.prediction_path.open() as lines:
                        summary["monitoring"] = monitor((json.loads(line) for line in lines), metadata)
                else:
                    summary["monitoring"] = monitor([], metadata)
            except (OSError, ValueError, TypeError, KeyError) as error:
                log.emit("monitoring_failed", error=error)
                summary["monitoring"] = {"signals": ["monitoring_unavailable"]}
        log.emit("runtime_finished", status=summary["status"])
        summary["log_write_failures"] = log.failures
        summary["kafka"] = publisher.close() if publisher else kafka_status
        summary["total_duration_seconds"] = time.perf_counter() - start_time
        (runtime_dir / summary_name).write_text(
            json.dumps(
                summary,
                indent=4,
                allow_nan=False
            )
        )

        print("\n========== RUN SUMMARY ==========")

        print(json.dumps(summary, indent=4))


if __name__ == "__main__":

    main()
