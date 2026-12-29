import argparse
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

from src.investigation.evidence_pipeline_v2 import (
    IncidentEvidencePipelineV2
)

from src.investigation.worker import (
    InvestigationWorker
)

from src.agents.workflow import build_workflow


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

    run_id = uuid.uuid4().hex[:8]

    runtime_dir = (
        ROOT / "reports/runtime_v2" / run_id
    )

    investigation_dir = (
        ROOT
        / "reports/investigations_v2"
        / run_id
    )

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

        worker = InvestigationWorker(
            pipeline=pipeline,
            workflow=build_workflow(),
            output_dir=investigation_dir,
            max_queue_size=5,
            max_attempts=2
        )

    metadata = registry.metadata()

    (runtime_dir / "model_metadata.json").write_text(
        json.dumps(metadata, indent=4)
    )

    print("\n========== AEGIS AI V2 ==========")

    print("Run ID:", run_id)

    print("Machine:", args.machine)

    print("Mode: experimental")

    print("Early prediction: disabled")

    print("Deployment approved: False")

    print("Automatic remediation: False")

    print("Replay range:", args.start, end)

    latencies = []

    processed = 0

    predictions = 0

    anomalies = 0

    submitted = 0

    skipped = 0

    status = "completed"

    start_time = time.perf_counter()

    try:

        # Replay earlier observations to reconstruct
        # detector state before the selected range.
        # Historical labels are never used.

        for step in range(args.start):

            engine.process(
                step,
                observations.iloc[step].to_numpy()
            )

        for step in range(args.start, end):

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

    except Exception:

        status = "failed"

        raise

    finally:

        streaming_duration = (
            time.perf_counter() - start_time
        )

        if worker is not None:

            print("\nWaiting for investigations...")

            worker.shutdown()

            worker_stats = worker.summary()

        else:

            worker_stats = {
                "submitted": 0,
                "completed": 0,
                "failed": 0
            }

        summary = {
            "run_id": run_id,
            "machine": args.machine,
            "status": status,
            "model_version": "2.0",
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
            "early_prediction_enabled": False,
            "deployment_approved": False,
            "automatic_remediation_allowed": False
        }

        (runtime_dir / "live_summary.json").write_text(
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
