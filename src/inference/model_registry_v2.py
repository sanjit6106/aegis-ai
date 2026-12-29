import json

from pathlib import Path

from src.anomaly_v2.frozen_config import (
    load_frozen,
    sha256_file,
    FROZEN_CONFIG
)



ROOT = Path(__file__).resolve().parents[2]

REPORT_PATH = (
    ROOT
    / "reports/anomaly_v2/heldout/final_results.json"
)


class ModelRegistryV2:

    def __init__(self):

        self.config = load_frozen()

        self.evaluation = json.loads(
            REPORT_PATH.read_text()
        )

        if not self.evaluation.get(
            "held_out_evaluation_completed"
        ):
            raise RuntimeError(
                "Held-out evaluation incomplete"
            )

        if (
            self.evaluation["config_sha256"]
            != sha256_file(FROZEN_CONFIG)
        ):
            raise RuntimeError(
                "Evaluation configuration mismatch"
            )

        if not self.evaluation["acceptance"][
            "streaming_parity_passed"
        ]:
            raise RuntimeError(
                "Streaming parity verification failed"
            )

        self.supported_machines = tuple(
            self.config["reserved_test_machines"]
        )

    def create_detector(self, machine):

        if machine not in self.supported_machines:
            raise ValueError(
                f"Unsupported machine: {machine}"
            )

        from src.anomaly_v2.runtime_detector import RuntimeEnsembleDetector

        # Each stream receives independent state.
        return RuntimeEnsembleDetector(machine)

    def metadata(self):

        acceptance = self.evaluation["acceptance"]

        return {
            "model_version": "2.0",
            "config_id": self.config["config_id"],
            "champion": self.config["champion"],
            "weights": self.config["weights"],
            "threshold": self.config["threshold"],
            "persistence": self.config["persistence"],
            "severe_threshold": self.config[
                "severe_threshold"
            ],
            "supported_machines": list(
                self.supported_machines
            ),
            "operating_mode": "experimental",
            "criteria_passed": acceptance[
                "criteria_passed"
            ],
            "criteria_total": acceptance[
                "criteria_total"
            ],
            "early_prediction_enabled": False,
            "deployment_approved": False,
            "automatic_remediation_allowed": False
        }
