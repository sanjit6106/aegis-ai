"""Versioned JSON snapshots of the numeric telemetry buffer."""
import pandas as pd


def encode_task(incident, prediction, history):
    if history.empty or not history.columns.is_unique:
        raise ValueError("Expected nonempty telemetry with unique columns")
    return {
        "version": 1,
        "incident": incident,
        "prediction": prediction,
        "history": history.to_dict(orient="tight"),
    }


def decode_task(record):
    payload = record["payload"]
    if payload.get("version") != 1:
        raise ValueError("Unsupported task version")
    incident = payload["incident"]
    if incident["incident_id"] != record["incident_id"]:
        raise ValueError("Task incident mismatch")
    return incident, payload["prediction"], pd.DataFrame.from_dict(
        payload["history"], orient="tight"
    )
