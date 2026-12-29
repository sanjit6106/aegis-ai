import numpy as np

from src.inference.buffer import TelemetryBuffer

from src.inference.model_registry_v2 import (
    ModelRegistryV2
)


class InferenceEngineV2:

    def __init__(
        self,
        machine,
        reference,
        registry=None
    ):

        self.machine = machine

        self.registry = (
            registry
            if registry is not None
            else ModelRegistryV2()
        )

        self.detector = self.registry.create_detector(
            machine
        )

        self.reference = reference.copy()

        self.buffer = TelemetryBuffer(
            columns=list(reference.columns),
            max_size=120
        )

    def process(self, time_step, observation):

        observation = np.asarray(
            observation,
            dtype=np.float64
        )

        if observation.shape != (
            self.reference.shape[1],
        ):
            raise ValueError(
                "Observation shape mismatch"
            )

        if not np.isfinite(observation).all():
            raise ValueError(
                "Non-finite telemetry observation"
            )

        self.buffer.append(
            time_step,
            observation
        )

        result = self.detector.process(
            time_step,
            observation
        )

        if result is None:
            return None

        result.update({
            "operating_mode": "experimental",
            "risk_score": None,
            "prediction_threshold": None,
            "prediction_horizon": None,
            "incident_warning": False,
            "early_prediction_enabled": False,
            "prediction_status": (
                "disabled_insufficient_reliability"
            ),
            "human_approval_required": True,
            "deployment_approved": False,
            "automatic_remediation_allowed": False
        })

        return result

    def history(self):

        return self.buffer.dataframe().copy()
