import numpy as np

from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline


class TelemetryPreprocessor:

    def __init__(self):

        self.pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("variance", VarianceThreshold(threshold=0.0)),
            ("scaler", StandardScaler())
        ])

    def fit(self, X):

        self.pipeline.fit(X)
        return self

    def transform(self, X):

        return self.pipeline.transform(X)

    def fit_transform(self, X):

        return self.pipeline.fit_transform(X)

    def get_selected_features(self, columns):

        mask = self.pipeline.named_steps[
            "variance"
        ].get_support()

        return np.asarray(columns)[mask].tolist()
