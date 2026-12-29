"""Content-addressed local release catalog. No model execution or promotion."""
import hashlib
import json
from pathlib import Path
from datetime import datetime, timezone
from uuid import uuid4

from src.anomaly_v2.frozen_config import FROZEN_CONFIG, sha256_file
from src.inference.model_registry_v2 import ModelRegistryV2, REPORT_PATH
from src.persistence.investigation_store import SAFETY

ARTIFACTS = frozenset({
    "preprocessor.joblib", "neural_preprocessor.joblib", "isolation_forest.joblib",
    "autoencoder_v2.pt", "lstm_v2.pt", "autoencoder_calibrator.joblib",
    "isolation_forest_calibrator.joblib", "lstm_calibrator.joblib",
})


def verified_manifest(directory, machine, config_hash):
    manifest = json.loads((directory / "training_manifest.json").read_text())
    if manifest["machine"] != machine or manifest["config_sha256"] != config_hash:
        raise ValueError("Machine or frozen configuration mismatch")
    if set(manifest["artifacts"]) != ARTIFACTS:
        raise ValueError("Unexpected or missing model artifacts")
    for name, expected in manifest["artifacts"].items():
        if sha256_file(directory / name) != expected:
            raise ValueError(f"Artifact verification failed: {name}")
    return manifest


def digest(identity):
    data = json.dumps(identity, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode()).hexdigest()


def release(machine, registry=None):
    registry = registry or ModelRegistryV2()
    if machine not in registry.supported_machines:
        raise ValueError("Unsupported machine")
    config_hash = sha256_file(FROZEN_CONFIG)
    directory = FROZEN_CONFIG.parent / machine
    manifest = verified_manifest(directory, machine, config_hash)
    evaluation = registry.evaluation
    if evaluation["config_sha256"] != config_hash or evaluation["config_id"] != registry.config["config_id"]:
        raise ValueError("Evaluation mismatch")
    identity = {
        "machine": machine, "model_version": registry.metadata()["model_version"],
        "config_id": registry.config["config_id"], "config_sha256": config_hash,
        "artifacts": manifest["artifacts"], "evaluation_sha256": sha256_file(REPORT_PATH),
        "training_manifest_sha256": sha256_file(directory / "training_manifest.json"),
    }
    return {"release_id": digest(identity), "identity": identity,
            "training_device": manifest["training_device"],
            "historical_observations": manifest["historical_observations"],
            "operating_mode": "experimental", **SAFETY}


def register(root, entry):
    if digest(entry["identity"]) != entry["release_id"]:
        raise ValueError("Release identifier mismatch")
    folder = Path(root) / "reports/model_registry"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / (entry["release_id"] + ".json")
    temp = folder / (uuid4().hex + ".tmp")
    temp.write_text(json.dumps({**entry, "registered_at": datetime.now(timezone.utc).isoformat()},
                               indent=2, allow_nan=False))
    try:
        path.hardlink_to(temp)
    except FileExistsError:
        existing = json.loads(path.read_text())
        if {k:v for k,v in existing.items() if k != "registered_at"} != entry:
            raise ValueError("Conflicting release record")
    finally:
        temp.unlink(missing_ok=True)
    return entry["release_id"]


def catalog(root):
    entries = []
    for path in sorted((Path(root) / "reports/model_registry").glob("*.json")):
        entry = json.loads(path.read_text())
        if entry["release_id"] != path.stem or digest(entry["identity"]) != path.stem:
            raise ValueError("Release record integrity failure")
        entries.append({**entry, **SAFETY})
    return sorted(entries, key=lambda r: r["registered_at"], reverse=True)


def inventory(root):
    registry = ModelRegistryV2()
    machines = []
    for machine in registry.supported_machines:
        try:
            entry = release(machine, registry)
            machines.append({"machine": machine, "verified": True, **entry})
        except (KeyError, TypeError, ValueError, OSError):
            machines.append({"machine": machine, "verified": False})
    return {"machines": machines, "registered": catalog(root),
            "acceptance": registry.evaluation["acceptance"], **SAFETY}
