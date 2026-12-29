import re
import shap
import numpy as np
import pandas as pd


class IncidentSHAPExplainer:

    def __init__(self, model, feature_names):

        self.model = model
        self.feature_names = feature_names

        self.explainer = shap.TreeExplainer(
            model,
            model_output="raw"
        )

    def explain(self, X):

        values = self.explainer.shap_values(X)

        values = np.asarray(values)

        if values.ndim != 2:
            raise ValueError(
                "Unexpected SHAP output dimensions"
            )

        return values

    def global_importance(self, X):

        values = self.explain(X)

        importance = np.abs(values).mean(axis=0)

        return pd.DataFrame({
            "feature": self.feature_names,
            "importance": importance
        }).sort_values(
            "importance",
            ascending=False
        ).reset_index(drop=True)

    def local_explanation(self, X, top_k=10):

        values = self.explain(X)[0]

        indices = np.argsort(
            np.abs(values)
        )[::-1][:top_k]

        evidence = []

        for index in indices:

            value = float(values[index])

            evidence.append({
                "feature": self.feature_names[index],
                "shap_value": value,
                "absolute_contribution": abs(value),
                "direction": (
                    "increases_risk"
                    if value > 0
                    else "decreases_risk"
                    if value < 0
                    else "neutral"
                )
            })

        return evidence

    def aggregate_metrics(self, X):

        values = self.explain(X)[0]

        contributions = {}

        for feature, value in zip(
            self.feature_names, values
        ):

            match = re.match(
                r"^(metric_\d+)", feature
            )

            metric = (
                match.group(1)
                if match
                else feature
            )

            if metric not in contributions:

                contributions[metric] = {
                    "metric": metric,
                    "absolute_contribution": 0.0,
                    "net_contribution": 0.0
                }

            contributions[metric][
                "absolute_contribution"
            ] += abs(float(value))

            contributions[metric][
                "net_contribution"
            ] += float(value)

        return sorted(
            contributions.values(),
            key=lambda x: x[
                "absolute_contribution"
            ],
            reverse=True
        )
