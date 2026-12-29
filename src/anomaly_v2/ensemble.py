import numpy as np

from itertools import combinations


DETECTORS = (
    "robust_zscore",
    "isolation_forest",
    "autoencoder",
    "lstm"
)


class WeightedEnsemble:

    def __init__(self, weights):

        if not weights:
            raise ValueError("Empty ensemble")

        unknown = set(weights) - set(DETECTORS)

        if unknown:
            raise ValueError(
                f"Unknown detectors: {unknown}"
            )

        values = np.asarray(
            list(weights.values()),
            dtype=float
        )

        if not np.isfinite(values).all():
            raise ValueError("Invalid weights")

        if (values < 0).any():
            raise ValueError("Negative weights")

        total = values.sum()

        if total <= 0:
            raise ValueError("Invalid weight sum")

        self.weights = {
            name: float(weight / total)
            for name, weight in weights.items()
            if weight > 0
        }

    def score(self, detector_scores):

        result = None

        for name, weight in self.weights.items():

            if name not in detector_scores:
                raise ValueError(
                    f"Missing detector: {name}"
                )

            scores = np.asarray(
                detector_scores[name],
                dtype=np.float64
            )

            if scores.ndim != 1:
                raise ValueError("Expected 1D scores")

            if not np.isfinite(scores).all():
                raise ValueError("Invalid scores")

            if ((scores < 0) | (scores > 1)).any():
                raise ValueError(
                    "Scores must be within [0, 1]"
                )

            if result is None:

                result = np.zeros_like(scores)

            if result.shape != scores.shape:

                raise ValueError(
                    "Score length mismatch"
                )

            result += weight * scores

        return np.clip(result, 0, 1)


def generate_candidates():

    candidates = {}

    for size in range(1, len(DETECTORS) + 1):

        for group in combinations(DETECTORS, size):

            equal_weights = {
                name: 1 / size
                for name in group
            }

            key = "+".join(group)

            candidates[f"{key}:equal"] = equal_weights

            if size == 1:
                continue

            for dominant in group:

                weights = {
                    name: (
                        0.6
                        if name == dominant
                        else 0.4 / (size - 1)
                    )
                    for name in group
                }

                candidates[
                    f"{key}:dominant={dominant}"
                ] = weights

    return candidates
