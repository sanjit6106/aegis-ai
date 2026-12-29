import numpy as np
import pandas as pd


class CorrelationAnalyzer:

    def __init__(self, threshold=0.75):

        self.threshold = threshold

    def analyze(self, history):

        matrix = history.corr(
            method="spearman"
        )

        relationships = []

        columns = matrix.columns

        for i in range(len(columns)):

            for j in range(i + 1, len(columns)):

                value = matrix.iloc[i, j]

                if not np.isfinite(value):
                    continue

                if abs(value) >= self.threshold:

                    relationships.append({
                        "source": columns[i],
                        "target": columns[j],
                        "correlation": float(value),
                        "strength": abs(float(value)),
                        "relationship": (
                            "positive"
                            if value > 0
                            else "negative"
                        )
                    })

        relationships.sort(
            key=lambda x: x["strength"],
            reverse=True
        )

        return matrix, relationships
