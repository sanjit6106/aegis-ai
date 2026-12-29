import numpy as np


class ScoreCalibrator:

    def __init__(self):

        self.reference_scores = None

    def fit(self, scores):

        scores = np.asarray(
            scores,
            dtype=np.float64
        ).reshape(-1)

        if len(scores) == 0:
            raise ValueError("Empty calibration data")

        if not np.isfinite(scores).all():
            raise ValueError("Invalid calibration scores")

        self.reference_scores = np.sort(scores)

        return self

    def transform(self, scores):

        if self.reference_scores is None:
            raise RuntimeError("Calibrator not fitted")

        scores = np.asarray(
            scores,
            dtype=np.float64
        )

        if not np.isfinite(scores).all():
            raise ValueError("Invalid scores")

        positions = np.searchsorted(
            self.reference_scores,
            scores,
            side="left"
        )

        return (
            positions
            / len(self.reference_scores)
        )


def persistence_filter(predictions, minimum=3):

    if minimum < 1:
        raise ValueError("Invalid persistence")

    predictions = np.asarray(
        predictions,
        dtype=np.int8
    )

    filtered = np.zeros_like(predictions)

    consecutive = 0

    for index, prediction in enumerate(predictions):

        if prediction == 1:

            consecutive += 1

        else:

            consecutive = 0

        if consecutive >= minimum:

            filtered[index] = 1

    return filtered
