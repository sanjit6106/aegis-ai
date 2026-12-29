import numpy as np

from sklearn.ensemble import IsolationForest


class IsolationForestDetector:

    def __init__(
        self,
        n_estimators=200,
        quantile=0.99,
        random_state=42
    ):

        self.quantile = quantile
        self.threshold = None

        self.model = IsolationForest(
            n_estimators=n_estimators,
            contamination="auto",
            max_samples="auto",
            random_state=random_state,
            n_jobs=-1
        )

    def fit(self, X):

        self.model.fit(X)

        return self

    def score(self, X):

        return -self.model.score_samples(X)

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
