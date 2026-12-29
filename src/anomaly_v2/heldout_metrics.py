import numpy as np

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score
)


def divide(a, b):

    return float(a / b) if b else 0.0


def macro_metrics(rows):

    result = {}

    for key in rows[0]:

        if key == "machine":

            continue

        values = [

            row[key]

            for row in rows

            if row[key] is not None

            and np.isfinite(row[key])
        ]

        result[key] = (

            float(np.mean(values))

            if values else None
        )

    return result


def micro_metrics(rows, labels, scores):

    def total(key):

        return int(sum(row[key] for row in rows))

    tp = total("true_positives")

    tn = total("true_negatives")

    fp = total("false_positives")

    fn = total("false_negatives")

    actual_events = total("actual_events")

    detected_events = total("detected_events")

    alert_events = total("alert_events")

    false_alert_events = total("false_alert_events")

    labels = np.asarray(labels)

    scores = np.asarray(scores)

    both_classes = len(np.unique(labels)) == 2

    return {

        "observations": tp + tn + fp + fn,

        "accuracy": divide(tp + tn, tp + tn + fp + fn),

        "precision": divide(tp, tp + fp),

        "recall": divide(tp, tp + fn),

        "f1_score": divide(2 * tp, 2 * tp + fp + fn),

        "false_positive_rate": divide(fp, fp + tn),

        "roc_auc": (

            float(roc_auc_score(labels, scores))

            if both_classes else None
        ),

        "average_precision": (

            float(average_precision_score(labels, scores))

            if both_classes else None
        ),

        "true_positives": tp,

        "true_negatives": tn,

        "false_positives": fp,

        "false_negatives": fn,

        "actual_events": actual_events,

        "detected_events": detected_events,

        "missed_events": actual_events - detected_events,

        "event_recall": divide(

            detected_events,

            actual_events
        ),

        "alert_events": alert_events,

        "false_alert_events": false_alert_events,

        "event_precision": divide(

            alert_events - false_alert_events,

            alert_events
        )
    }

