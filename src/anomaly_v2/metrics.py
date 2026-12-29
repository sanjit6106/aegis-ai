import numpy as np

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix
)


def find_events(values):

    values = np.asarray(
        values,
        dtype=np.int8
    )

    padded = np.pad(
        values,
        (1, 1)
    )

    changes = np.diff(padded)

    starts = np.flatnonzero(
        changes == 1
    )

    ends = np.flatnonzero(
        changes == -1
    ) - 1

    return list(
        zip(starts, ends)
    )


def evaluate_anomalies(
    labels,
    predictions,
    scores
):

    labels = np.asarray(labels)
    predictions = np.asarray(predictions)
    scores = np.asarray(scores)

    if not (
        len(labels)
        == len(predictions)
        == len(scores)
    ):

        raise ValueError("Length mismatch")

    tn, fp, fn, tp = confusion_matrix(
        labels,
        predictions,
        labels=[0, 1]
    ).ravel()

    actual_events = find_events(labels)

    alert_events = find_events(predictions)

    detected = 0
    delays = []

    for start, end in actual_events:

        alerts = np.flatnonzero(
            predictions[start:end + 1]
        )

        if len(alerts):

            detected += 1

            delays.append(
                int(alerts[0])
            )

    matched_alerts = 0

    for start, end in alert_events:

        if labels[start:end + 1].any():

            matched_alerts += 1

    both_classes = (
        len(np.unique(labels)) == 2
    )

    return {

        "accuracy": float(
            accuracy_score(labels, predictions)
        ),

        "precision": float(
            precision_score(
                labels,
                predictions,
                zero_division=0
            )
        ),

        "recall": float(
            recall_score(
                labels,
                predictions,
                zero_division=0
            )
        ),

        "f1_score": float(
            f1_score(
                labels,
                predictions,
                zero_division=0
            )
        ),

        "roc_auc": (
            float(roc_auc_score(labels, scores))
            if both_classes else None
        ),

        "average_precision": (
            float(
                average_precision_score(
                    labels,
                    scores
                )
            )
            if both_classes else None
        ),

        "false_positive_rate": (
            float(fp / (fp + tn))
            if fp + tn else None
        ),

        "true_positives": int(tp),

        "true_negatives": int(tn),

        "false_positives": int(fp),

        "false_negatives": int(fn),

        "actual_events": len(actual_events),

        "detected_events": detected,

        "missed_events": (
            len(actual_events) - detected
        ),

        "event_recall": (
            detected / len(actual_events)
            if actual_events else None
        ),

        "alert_events": len(alert_events),

        "false_alert_events": (
            len(alert_events) - matched_alerts
        ),

        "event_precision": (
            matched_alerts / len(alert_events)
            if alert_events else 0.0
        ),

        "mean_detection_delay": (
            float(np.mean(delays))
            if delays else None
        ),

        "median_detection_delay": (
            float(np.median(delays))
            if delays else None
        )
    }
