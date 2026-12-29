from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix
)


def evaluate_model(y_true, y_pred, scores):

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    ).ravel()

    return {
        "accuracy": float(
            accuracy_score(y_true, y_pred)
        ),

        "precision": float(
            precision_score(
                y_true, y_pred, zero_division=0
            )
        ),

        "recall": float(
            recall_score(
                y_true, y_pred, zero_division=0
            )
        ),

        "f1_score": float(
            f1_score(
                y_true, y_pred, zero_division=0
            )
        ),

        "roc_auc": float(
            roc_auc_score(y_true, scores)
        ),

        "average_precision": float(
            average_precision_score(y_true, scores)
        ),

        "false_positive_rate": float(
            fp / max(fp + tn, 1)
        ),

        "true_positives": int(tp),
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn)
    }
