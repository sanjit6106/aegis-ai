import argparse
import json
import time
import uuid

import numpy as np

from pathlib import Path
from datetime import datetime, timezone

from src.ingestion.smd_loader import SMDLoader

from src.inference.engine import InferenceEngine
from src.inference.event_store import EventStore

from src.inference.incident_manager import (
    IncidentManager
)


ROOT = Path(__file__).resolve().parents[1]


def main():

    parser = argparse.ArgumentParser()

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
        default=0.1
    )

    args = parser.parse_args()

    if (
        args.start < 0
        or args.limit <= 0
        or args.interval < 0
    ):

        parser.error("Invalid streaming arguments")

    print("\nAEGIS AI - STREAMING INFERENCE")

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

    store = EventStore(run_dir)

    end = min(
        args.start + args.limit,
        len(test)
    )

    warmup_start = max(
        0,
        args.start - 119
    )

    for step in range(
        warmup_start,
        args.start
    ):

        engine.buffer.append(
            step,
            test.iloc[step].to_numpy()
        )

    latencies = []

    processed = 0
    predictions = 0
    anomalies = 0
    warnings = 0

    start_time = time.perf_counter()

    print("Machine:", machine)
    print("Start step:", args.start)
    print("End step:", end - 1)
    print("Replay interval:", args.interval)
    print("Run directory:", run_dir)

    print("\nStarting telemetry replay...\n")

    try:

        for step in range(args.start, end):

            observation = test.iloc[
                step
            ].to_numpy()

            result = engine.process(
                step,
                observation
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

                status = (
                    "ANOMALY + WARNING"
                    if (
                        result["is_anomaly"]
                        and result["incident_warning"]
                    )
                    else "ANOMALY"
                    if result["is_anomaly"]
                    else "WARNING"
                    if result["incident_warning"]
                    else "NORMAL"
                )

                print(
                    f"Step {step:05d} | "
                    f"Anomaly: "
                    f"{result['anomaly_score']:.4f} | "
                    f"Risk: "
                    f"{result['risk_score']:.4f} | "
                    f"{status} | "
                    f"{result['inference_latency_ms']:.2f} ms"
                )

                for event in events:

                    store.save_incident(event)

                    print(
                        "\n[INCIDENT]",
                        event["event_type"],
                        event["incident"]["incident_id"],
                        "\n"
                    )

            time.sleep(args.interval)

    except KeyboardInterrupt:

        print("\nStreaming stopped by user.")

    finally:

        duration = (
            time.perf_counter() - start_time
        )

        summary = {
            "run_id": run_id,
            "machine": machine,

            "generated_at": datetime.now(
                timezone.utc
            ).isoformat(),

            "observations_processed": processed,

            "predictions_generated": predictions,

            "anomalous_observations": anomalies,

            "predictive_warnings": warnings,

            "incidents_created":
                manager.incidents_created,

            "incidents_closed":
                manager.incidents_closed,

            "active_incident":
                manager.active_incident,

            "mean_latency_ms": (
                float(np.mean(latencies))
                if latencies else None
            ),

            "p95_latency_ms": (
                float(np.percentile(latencies, 95))
                if latencies else None
            ),

            "runtime_seconds": round(
                duration, 2
            )
        }

        with open(
            run_dir / "stream_summary.json",
            "w"
        ) as file:

            json.dump(
                summary,
                file,
                indent=4
            )

        print("\n========== STREAM SUMMARY ==========")

        for key, value in summary.items():

            print(f"{key}: {value}")

        print("\nReports saved to:", run_dir)


if __name__ == "__main__":

    main()
