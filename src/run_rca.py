import json

import numpy as np
import pandas as pd
import networkx as nx

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from pathlib import Path
from datetime import datetime, timezone

from src.ingestion.smd_loader import SMDLoader

from src.rca.deviation import DeviationAnalyzer
from src.rca.correlation import CorrelationAnalyzer
from src.rca.temporal_analysis import TemporalAnalyzer
from src.rca.ranker import RootCauseRanker
from src.rca.dependency_graph import DependencyGraph


ROOT = Path(__file__).resolve().parents[1]

REPORT_DIR = ROOT / "reports/rca"
FIGURE_DIR = ROOT / "reports/figures"

REPORT_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

HISTORY_WINDOW = 120


def main():

    print("\nAEGIS AI - ROOT CAUSE ANALYSIS")

    evidence_path = (
        ROOT
        / "reports/explainability"
        / "incident_evidence.json"
    )

    with open(evidence_path) as file:

        evidence = json.load(file)

    machine = evidence["machine"]

    time_step = int(
        evidence["time_step"]
    )

    train, test, _ = SMDLoader(
        machine
    ).load()

    if not 0 <= time_step < len(test):
        raise ValueError("Invalid time step")

    observation = test.iloc[time_step]

    start = max(
        0,
        time_step - HISTORY_WINDOW + 1
    )

    history = test.iloc[
        start:time_step + 1
    ]

    print("Machine:", machine)
    print("Investigation time step:", time_step)
    print("History samples:", len(history))

    print("\nAnalyzing metric deviations...")

    deviations = DeviationAnalyzer().analyze(
        train,
        observation
    )

    deviations.to_csv(
        REPORT_DIR / "metric_deviations.csv",
        index=False
    )

    print("Analyzing metric correlations...")

    matrix, relationships = (
        CorrelationAnalyzer().analyze(history)
    )

    matrix.to_csv(
        REPORT_DIR / "correlation_matrix.csv"
    )

    print("Analyzing temporal deviations...")

    temporal = TemporalAnalyzer().analyze(
        train,
        history,
        time_step
    )

    pd.DataFrame(temporal).to_csv(
        REPORT_DIR / "incident_timeline.csv",
        index=False
    )

    print("Ranking root cause hypotheses...")

    ranking = RootCauseRanker().rank(
        deviations,
        temporal,
        evidence
    )

    ranking.to_csv(
        REPORT_DIR / "root_cause_ranking.csv",
        index=False
    )

    print("\n========== TOP 10 HYPOTHESES ==========")

    columns = [
        "rank",
        "metric",
        "hypothesis_score",
        "absolute_deviation"
    ]

    print(
        ranking[columns]
        .head(10)
        .round(4)
        .to_string(index=False)
    )

    graph_builder = DependencyGraph()

    graph = graph_builder.build(
        relationships,
        ranking
    )

    graph_builder.visualize(
        graph,
        FIGURE_DIR / "metric_dependency_graph.png"
    )

    nx.write_graphml(
        graph,
        REPORT_DIR / "metric_dependency_graph.graphml"
    )

    top = ranking.head(10)

    plt.figure(figsize=(10, 7))

    plt.barh(
        top["metric"][::-1],
        top["hypothesis_score"][::-1]
    )

    plt.xlabel("Hypothesis score")
    plt.title("Aegis AI - Root Cause Hypotheses")
    plt.xlim(0, 100)
    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "root_cause_ranking.png",
        dpi=150
    )

    plt.close()

    top_metrics = ranking.head(5)[
        "metric"
    ].tolist()

    median = train[top_metrics].median()

    scale = train[top_metrics].std(
        ddof=0
    ).replace(0, 1e-8)

    normalized = (
        history[top_metrics] - median
    ) / scale

    normalized.plot(
        figsize=(13, 7)
    )

    plt.axvline(
        time_step,
        linestyle="--",
        label="Investigation time"
    )

    plt.xlabel("Time step")
    plt.ylabel("Standardized deviation")
    plt.title("Aegis AI - Incident Timeline")
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "incident_timeline.png",
        dpi=150
    )

    plt.close()

    hypotheses = json.loads(
        ranking.head(10).to_json(
            orient="records"
        )
    )

    report = {
        "schema_version": "1.0",

        "generated_at": datetime.now(
            timezone.utc
        ).isoformat(),

        "machine": machine,

        "time_step": time_step,

        "incident_prediction": evidence[
            "incident_prediction"
        ],

        "history_window": {
            "start": start,
            "end": time_step,
            "samples": len(history)
        },

        "investigation_status": (
            "hypotheses_generated"
        ),

        "primary_hypothesis": (
            hypotheses[0]
            if hypotheses
            else None
        ),

        "ranked_hypotheses": hypotheses,

        "metric_relationships": relationships,

        "temporal_evidence": temporal,

        "explainability_evidence": evidence[
            "feature_attribution"
        ],

        "limitations": [
            "Hypothesis scores are heuristic.",
            "Correlation does not establish causality.",
            "Temporal precedence is not causal proof.",
            "SMD metrics are anonymous.",
            "Human investigation is required."
        ],

        "human_approval_required": True,

        "automatic_remediation_allowed": False
    }

    with open(
        REPORT_DIR / "diagnostic_report.json",
        "w"
    ) as file:

        json.dump(
            report,
            file,
            indent=4,
            allow_nan=False
        )

    print("\n========== DIAGNOSTIC SUMMARY ==========")

    if hypotheses:

        print(
            "Primary candidate:",
            hypotheses[0]["metric"]
        )

        print(
            "Hypothesis score:",
            round(
                hypotheses[0]["hypothesis_score"],
                4
            )
        )

    print(
        "Correlated metric pairs:",
        len(relationships)
    )

    print("Graph nodes:", graph.number_of_nodes())
    print("Graph edges:", graph.number_of_edges())

    print("\nRoot cause analysis completed.")
    print("Reports saved to:", REPORT_DIR)


if __name__ == "__main__":
    main()
