import numpy as np

from sklearn.ensemble import IsolationForest


class RobustZScoreDetector:

    def __init__(self, top_k=3):

        if top_k < 1:
            raise ValueError("top_k must be positive")

        self.top_k = top_k

    def fit(self, X):

        return self

    def score(self, X):

        X = np.asarray(X)

        absolute = np.abs(X)

        k = min(
            self.top_k,
            X.shape[1]
        )

        largest = np.partition(
            absolute,
            -k,
            axis=1
        )[:, -k:]

        return largest.mean(axis=1)


class IsolationForestV2:

    def __init__(
        self,
        n_estimators=200,
        random_state=42
    ):

        self.model = IsolationForest(

            n_estimators=n_estimators,

            max_samples=512,

            contamination="auto",

            max_features=1.0,

            random_state=random_state,

            n_jobs=4
        )

    def fit(self, X):

      self.model.set_params(
        max_samples=min(512, len(X))
    )

      self.model.fit(X)

      return self

    def score(self, X):

        return -self.model.score_samples(X)
