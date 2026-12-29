import json
import joblib

from pathlib import Path
from xgboost import XGBClassifier


ROOT = Path(__file__).resolve().parents[2]


class ModelRegistry:

    def __init__(self):

        self.loaded = False

    def load(self):

        if self.loaded:
            return self

        anomaly_dir = ROOT / "models/smd"
        prediction_dir = ROOT / "models/prediction"

        print("[Registry] Loading Isolation Forest")

        self.anomaly_preprocessor = joblib.load(
            anomaly_dir / "preprocessor.joblib"
        )

        self.anomaly_model = joblib.load(
            anomaly_dir / "isolation_forest.joblib"
        )

        print("[Registry] Loading incident predictor")

        self.prediction_preprocessor = joblib.load(
            prediction_dir / "preprocessor.joblib"
        )

        self.dataset_builder = joblib.load(
            prediction_dir / "dataset_builder.joblib"
        )

        self.prediction_model = XGBClassifier()

        self.prediction_model.load_model(
            prediction_dir / "incident_predictor.json"
        )

        with open(
            prediction_dir / "config.json"
        ) as file:

            self.prediction_config = json.load(file)

        self.prediction_threshold = float(
            self.prediction_config["threshold"]
        )

        self.anomaly_threshold = float(
            self.anomaly_model.threshold
        )

        self.loaded = True

        print("[Registry] All models loaded")

        return self
