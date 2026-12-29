import time
import numpy as np

from src.inference.buffer import TelemetryBuffer
from src.inference.model_registry import ModelRegistry


class InferenceEngine:

    def __init__(
        self,
        machine,
        reference,
        registry=None
    ):

        if machine != "machine-1-1":

            raise ValueError(
                "Current anomaly model supports "
                "machine-1-1 only"
            )

        self.machine = machine

        self.registry = (
            registry or ModelRegistry()
        ).load()

        self.buffer = TelemetryBuffer(
            columns=reference.columns,
            max_size=120
        )

        self.reference_median = reference.median()

        scale = (
            reference.quantile(0.75)
            - reference.quantile(0.25)
        )

        self.reference_scale = scale.where(
            scale > 1e-8,
            1.0
        )

    def process(
        self,
        time_step,
        observation
    ):

        start = time.perf_counter()

        self.buffer.append(
            time_step,
            observation
        )

        if not self.buffer.ready(30):
            return None

        current = self.buffer.latest()

        anomaly_input = (
            self.registry
            .anomaly_preprocessor
            .transform(current)
        )

        anomaly_score = float(
            self.registry.anomaly_model.score(
                anomaly_input
            )[0]
        )

        is_anomaly = (
            anomaly_score
            > self.registry.anomaly_threshold
        )

        history = self.buffer.dataframe()

        normalized = (
            history - self.reference_median
        ) / self.reference_scale

        features = (
            self.registry
            .dataset_builder
            .extractor
            .transform(normalized)
        )

        if features.empty:
            return None

        prediction_input = (
            self.registry
            .prediction_preprocessor
            .transform(features.iloc[[-1]])
            .astype(np.float32)
        )

        risk_score = float(
            self.registry
            .prediction_model
            .predict_proba(prediction_input)[0, 1]
        )

        incident_warning = (
            risk_score
            >= self.registry.prediction_threshold
        )

        latency = (
            time.perf_counter() - start
        ) * 1000

        return {
            "machine": self.machine,
            "time_step": int(time_step),

            "anomaly_score": anomaly_score,

            "anomaly_threshold":
                self.registry.anomaly_threshold,

            "is_anomaly": bool(is_anomaly),

            "risk_score": risk_score,

            "prediction_threshold":
                self.registry.prediction_threshold,

            "incident_warning": bool(
                incident_warning
            ),

            "prediction_horizon": int(
                self.registry
                .prediction_config["horizon"]
            ),

            "inference_latency_ms": round(
                latency, 4
            )
        }
