import numpy as np


class ZScoreDetector:

    def __init__(self, quantile=0.99):

        self.quantile = quantile
        self.threshold = None
        self.mean = None
        self.std = None

    def fit(self, X):

        self.mean = np.mean(X, axis=0)

        self.std = np.std(X, axis=0)

        self.std = np.where(
            self.std < 1e-8,
            1.0,
            self.std
        )

        return self

    def score(self, X):

        z_scores = np.abs(
            (X - self.mean) / self.std
        )

        return np.max(z_scores, axis=1)

    def calibrate(self, X):

        scores = self.score(X)

        self.threshold = float(
            np.quantile(scores, self.quantile)
        )

        return self

    def predict(self, X):

        if self.threshold is None:
            raise RuntimeError("Calibrate the model first.")

        return (
            self.score(X) > self.threshold
        ).astype(int)
