import json
import time
import uuid

from pathlib import Path
from datetime import datetime, timezone

from src.agents.workflow import build_workflow


ROOT = Path(__file__).resolve().parents[1]

REPORT_DIR = ROOT / "reports/agents"

REPORT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


def main():

    print(
        "\nAEGIS AI - MULTI-AGENT INVESTIGATION"
    )

    evidence_path = (
        ROOT
        / "reports/rca"
        / "diagnostic_report.json"
    )

    with open(evidence_path) as file:

        evidence = json.load(file)

    incident_id = (
        "AEGIS-"
        + uuid.uuid4().hex[:8].upper()
    )

    print("Incident ID:", incident_id)
    print("Machine:", evidence["machine"])
    print("Time step:", evidence["time_step"])

    workflow = build_workflow()

    initial_state = {
        "incident_id": incident_id,
        "evidence": evidence,
        "retry_count": 0,
        "evidence_accepted": False,
        "status": "initialized",
        "execution_log": [],
        "human_approval_required": True,
        "automatic_remediation_allowed": False
    }

    start = time.perf_counter()

    result = workflow.invoke(
        initial_state,
        config={
            "recursion_limit": 25
        }
    )

    duration = round(
        time.perf_counter() - start,
        2
    )

    result["execution_time_seconds"] = duration

    result["generated_at"] = datetime.now(
        timezone.utc
    ).isoformat()

    with open(
        REPORT_DIR / "investigation_result.json",
        "w"
    ) as file:

        json.dump(
            result,
            file,
            indent=4
        )

    header = (
        f"Incident ID: {incident_id}\n\n"
        f"Status: {result['status']}\n\n"
        "Human approval required: Yes\n\n"
        "Automatic remediation: Disabled\n\n"
    )

    report = (
        header
        + result["final_report"]
    )

    (
        REPORT_DIR / "incident_report.md"
    ).write_text(
        report,
        encoding="utf-8"
    )

    (
        REPORT_DIR / "workflow.mmd"
    ).write_text(
        workflow.get_graph().draw_mermaid(),
        encoding="utf-8"
    )

    summary = {
        "incident_id": incident_id,
        "machine": evidence["machine"],
        "time_step": evidence["time_step"],
        "diagnostic_attempts": result[
            "retry_count"
        ],
        "evidence_accepted": result[
            "evidence_accepted"
        ],
        "status": result["status"],
        "execution_time_seconds": duration,
        "human_approval_required": True,
        "automatic_remediation_allowed": False
    }

    with open(
        REPORT_DIR / "investigation_summary.json",
        "w"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4
        )

    print("\n========== INVESTIGATION SUMMARY ==========")

    for key, value in summary.items():

        print(f"{key}: {value}")

    print("\nMulti-agent investigation completed.")

    print("Reports saved to:", REPORT_DIR)


if __name__ == "__main__":

    main()
