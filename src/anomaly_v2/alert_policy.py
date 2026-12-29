import numpy as np


class AlertPolicy:

    def __init__(
        self,
        threshold=0.99,
        persistence=3,
        severe_threshold=None
    ):

        if not 0 <= threshold <= 1:

            raise ValueError("Invalid threshold")

        if persistence < 1:

            raise ValueError("Invalid persistence")

        if severe_threshold is not None:

            if not threshold <= severe_threshold <= 1:

                raise ValueError(
                    "Invalid severe threshold"
                )

        self.threshold = threshold

        self.persistence = persistence

        self.severe_threshold = severe_threshold

        self.reset()

    def reset(self):

        self.consecutive = 0

    def update(self, score):

        score = float(score)

        if not np.isfinite(score):

            raise ValueError("Invalid score")

        if not 0 <= score <= 1:

            raise ValueError("Score out of range")

        if score >= self.threshold:

            self.consecutive += 1

        else:

            self.consecutive = 0

        severe = (
            self.severe_threshold is not None
            and score >= self.severe_threshold
        )

        persistent = (
            self.consecutive >= self.persistence
        )

        return int(severe or persistent)

    def apply(self, scores):

        self.reset()

        scores = np.asarray(
            scores,
            dtype=np.float64
        )

        if scores.ndim != 1:

            raise ValueError("Expected 1D scores")

        if not np.isfinite(scores).all():

            raise ValueError("Invalid scores")

        if ((scores < 0) | (scores > 1)).any():

            raise ValueError("Score out of range")

        raw = scores >= self.threshold

        # Vectorized consecutive-run calculation.

        indices = np.arange(len(scores))

        last_normal = np.maximum.accumulate(

            np.where(raw, -1, indices)
        )

        consecutive = indices - last_normal

        predictions = (
            consecutive >= self.persistence
        )

        if self.severe_threshold is not None:

            predictions |= (
                scores >= self.severe_threshold
            )

        if len(consecutive):

            self.consecutive = int(
                consecutive[-1]
            )

        return predictions.astype(np.int8)
