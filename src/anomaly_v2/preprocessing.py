import numpy as np


class RobustPreprocessor:

    def __init__(self, epsilon=1e-6):

        self.epsilon = epsilon
        self.center = None
        self.scale = None

    def fit(self, X):

        X = np.asarray(X, dtype=np.float64)

        if X.ndim != 2 or len(X) == 0:
            raise ValueError("Invalid training data")

        if not np.isfinite(X).all():
            raise ValueError("Non-finite training values")

        self.center = np.median(X, axis=0)

        mad = np.median(
            np.abs(X - self.center),
            axis=0
        ) * 1.4826

        std = np.std(X, axis=0)

        self.scale = np.where(
            mad > self.epsilon,
            mad,
            std
        )

        self.scale = np.where(
            self.scale > self.epsilon,
            self.scale,
            1.0
        )

        return self

    def transform(self, X):

        if self.center is None:
            raise RuntimeError("Preprocessor not fitted")

        X = np.asarray(X, dtype=np.float64)

        if X.ndim != 2:
            raise ValueError("Expected 2D input")

        if X.shape[1] != len(self.center):
            raise ValueError("Feature count mismatch")

        if not np.isfinite(X).all():
            raise ValueError("Non-finite input values")

        normalized = (
            X - self.center
        ) / self.scale

        return np.clip(
            normalized,
            -100,
            100
        ).astype(np.float32)

    def fit_transform(self, X):

        return self.fit(X).transform(X)
