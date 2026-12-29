import argparse
import json
import time
import uuid

import numpy as np

from pathlib import Path

from src.ingestion.smd_loader import SMDLoader

from src.inference.engine import InferenceEngine
from src.inference.event_store import EventStore

from src.inference.incident_manager import (
    IncidentManager
)

from src.investigation.evidence_pipeline import (
    IncidentEvidencePipeline
)

from src.investigation.worker import (
    InvestigationWorker
)

from src.agents.workflow import build_workflow


ROOT = Path(__file__).resolve().parents[1]


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--start",
        type=int,
        default=27400
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=300
    )

    parser.add_argument(
        "--interval",
        type=float,
        default=0.1
    )

    parser.add_argument(
        "--max-investigations",
        type=int,
        default=1
    )

    args = parser.parse_args()

    if (
        args.start < 0
        or args.limit <= 0
        or args.interval < 0
        or args.max_investigations < 0
    ):
        parser.error("Invalid arguments")

    print(
        "\nAEGIS AI - AUTONOMOUS INCIDENT INTELLIGENCE"
    )

    machine = "machine-1-1"

    train, test, _ = SMDLoader(
        machine
    ).load()

    if args.start >= len(test):
        parser.error("Start exceeds dataset size")

    engine = InferenceEngine(
        machine=machine,
        reference=train
    )

    manager = IncidentManager(
        persistence=3,
        recovery_steps=5,
        cooldown_steps=20
    )

    run_id = uuid.uuid4().hex[:8]

    run_dir = (
        ROOT / "reports/runtime" / run_id
    )

    investigation_dir = (
        ROOT / "reports/investigations" / run_id
    )

    store = EventStore(run_dir)

    pipeline = IncidentEvidencePipeline(
        registry=engine.registry,
        reference=train
    )

    workflow = build_workflow()

    for step in range(
        max(0, args.start - 119),
        args.start
    ):

        engine.buffer.append(
            step,
            test.iloc[step].to_numpy()
        )

    worker = InvestigationWorker(
        pipeline=pipeline,
        workflow=workflow,
        output_dir=investigation_dir,
        max_queue_size=5,
        max_attempts=2
    )

    end = min(
        args.start + args.limit,
        len(test)
    )

    processed = 0
    predictions = 0
    anomalies = 0
    warnings = 0
    submitted = 0
    skipped = 0

    latencies = []

    started = time.perf_counter()

    print("Run ID:", run_id)
    print("Machine:", machine)
    print("Investigation worker started")

    try:

        for step in range(args.start, end):

            result = engine.process(
                step,
                test.iloc[step].to_numpy()
            )

            processed += 1

            if result is not None:

                predictions += 1

                anomalies += int(
                    result["is_anomaly"]
                )

                warnings += int(
                    result["incident_warning"]
                )

                latencies.append(
                    result["inference_latency_ms"]
                )

                store.save_prediction(result)

                events = manager.process(result)

                print(
                    f"Step {step:05d} | "
                    f"Anomaly: "
                    f"{result['is_anomaly']} | "
                    f"Risk: "
                    f"{result['risk_score']:.4f} | "
                    f"Latency: "
                    f"{result['inference_latency_ms']:.2f} ms"
                )

                for event in events:

                    store.save_incident(event)

                    incident = event["incident"]

                    print(
                        "[Incident]",
                        event["event_type"],
                        incident["incident_id"]
                    )

                    if (
                        event["event_type"]
                        != "incident_opened"
                    ):
                        continue

                    if (
                        submitted
                        >= args.max_investigations
                    ):

                        skipped += 1

                        store.save_incident({
                            "event_type":
                                "investigation_skipped",
                            "incident_id":
                                incident["incident_id"],
                            "reason":
                                "investigation_limit"
                        })

                        continue

                    status = worker.submit(
                        incident=incident,
                        prediction=result,
                        history=engine.buffer.dataframe()
                    )

                    store.save_incident({
                        "event_type":
                            "investigation_submission",
                        "incident_id":
                            incident["incident_id"],
                        "status": status
                    })

                    if status == "queued":
                        submitted += 1

                    print(
                        "[Investigation]",
                        incident["incident_id"],
                        status
                    )

            time.sleep(args.interval)

    except KeyboardInterrupt:

        print("\nTelemetry replay interrupted.")

    finally:

        streaming_duration = (
            time.perf_counter() - started
        )

        worker.shutdown()

        total_duration = (
            time.perf_counter() - started
        )

        summary = {
            "run_id": run_id,
            "machine": machine,

            "observations_processed": processed,

            "predictions_generated": predictions,

            "anomalous_observations": anomalies,

            "predictive_warnings": warnings,

            "incidents_created":
                manager.incidents_created,

            "incidents_closed":
                manager.incidents_closed,

            "investigations_skipped": skipped,

            "investigation_worker":
                worker.summary(),

            "mean_inference_latency_ms": (
                float(np.mean(latencies))
                if latencies else None
            ),

            "p95_inference_latency_ms": (
                float(np.percentile(latencies, 95))
                if latencies else None
            ),

            "streaming_duration_seconds":
                round(streaming_duration, 2),

            "total_duration_seconds":
                round(total_duration, 2),

            "automatic_remediation_allowed": False
        }

        with open(
            run_dir / "live_summary.json",
            "w"
        ) as file:

            json.dump(
                summary,
                file,
                indent=4
            )

        print("\n========== LIVE SYSTEM SUMMARY ==========")

        print(
            json.dumps(
                summary,
                indent=4
            )
        )

        print("\nRuntime reports:", run_dir)

        print(
            "Investigation reports:",
            investigation_dir
        )


if __name__ == "__main__":

    main()
