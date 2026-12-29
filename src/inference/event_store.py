import json

from pathlib import Path


class EventStore:

    def __init__(self, directory):

        self.directory = Path(directory)

        self.directory.mkdir(
            parents=True,
            exist_ok=True
        )

        self.prediction_path = (
            self.directory / "predictions.jsonl"
        )

        self.incident_path = (
            self.directory / "incidents.jsonl"
        )

    @staticmethod
    def append(path, data):

        with open(
            path,
            "a",
            encoding="utf-8"
        ) as file:

            file.write(
                json.dumps(
                    data,
                    allow_nan=False
                ) + "\n"
            )

    def save_prediction(self, prediction):

        self.append(
            self.prediction_path,
            prediction
        )

    def save_incident(self, event):

        self.append(
            self.incident_path,
            event
        )
