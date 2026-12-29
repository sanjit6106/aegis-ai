import numpy as np

from sklearn.metrics import (
    precision_recall_curve
)


def optimize_threshold(
    y_true,
    scores,
    max_false_alerts=10
):

    y_true = np.asarray(y_true)
    scores = np.asarray(scores)

    if len(y_true) != len(scores):
        raise ValueError("Length mismatch")

    if len(np.unique(y_true)) != 2:
        raise ValueError("Both classes required")

    if not np.isfinite(scores).all():
        raise ValueError("Invalid prediction scores")

    precision, recall, thresholds = (
        precision_recall_curve(
            y_true,
            scores
        )
    )

    precision = precision[:-1]
    recall = recall[:-1]

    f1 = (
        2 * precision * recall
        / np.maximum(
            precision + recall,
            1e-12
        )
    )

    order = np.argsort(scores)

    sorted_scores = scores[order]

    sorted_negative = (
        y_true[order] == 0
    ).astype(int)

    suffix_negatives = np.concatenate([
        np.cumsum(
            sorted_negative[::-1]
        )[::-1],
        [0]
    ])

    positions = np.searchsorted(
        sorted_scores,
        thresholds,
        side="left"
    )

    false_positives = suffix_negatives[
        positions
    ]

    false_alert_rate = (
        false_positives
        / len(y_true)
        * 1000
    )

    feasible = np.flatnonzero(
        (false_alert_rate <= max_false_alerts)
        & (recall > 0)
    )

    if len(feasible) == 0:

        return {
            "threshold": float(
                np.nextafter(
                    scores.max(),
                    np.inf
                )
            ),
            "precision": 0.0,
            "recall": 0.0,
            "f1_score": 0.0,
            "false_alerts_per_1000": 0.0,
            "constraint_satisfied": True,
            "useful_threshold_found": False
        }

    best = feasible[
        np.argmax(f1[feasible])
    ]

    return {
        "threshold": float(thresholds[best]),
        "precision": float(precision[best]),
        "recall": float(recall[best]),
        "f1_score": float(f1[best]),
        "false_alerts_per_1000": float(
            false_alert_rate[best]
        ),
        "constraint_satisfied": True,
        "useful_threshold_found": True
    }
