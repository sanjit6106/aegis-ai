import hashlib
import json

from pathlib import Path

from src.optimization.splits import TEST_MACHINES


ROOT = Path(__file__).resolve().parents[2]

SOURCE = (
    ROOT
    / "models/anomaly_v2/ensemble/champion_config.json"
)

FROZEN_DIR = ROOT / "models/anomaly_v2/heldout"

FROZEN_CONFIG = FROZEN_DIR / "frozen_config.json"

MANIFEST = FROZEN_DIR / "config_manifest.json"


def sha256_file(path):

    return hashlib.sha256(
        Path(path).read_bytes()
    ).hexdigest()


def validate_config(config):

    if not config.get("champion"):

        raise ValueError("No selected champion")

    if config.get("deployment_approved") is not False:

        raise ValueError("Unexpected deployment approval")

    if config["reserved_test_machines"] != TEST_MACHINES:

        raise ValueError("Reserved machine mismatch")

    if config["config_id"] != 3365:

        raise ValueError("Unexpected champion ID")

    expected = {
        "isolation_forest",
        "autoencoder",
        "lstm"
    }

    if set(config["weights"]) != expected:

        raise ValueError("Unexpected detector selection")

    if any(
        abs(weight - 1 / 3) > 1e-12
        for weight in config["weights"].values()
    ):

        raise ValueError("Unexpected ensemble weights")

    if config["threshold"] != 0.99:

        raise ValueError("Threshold changed")

    if config["persistence"] != 3:

        raise ValueError("Persistence changed")

    if config["severe_threshold"] != 1.0:

        raise ValueError("Immediate alert threshold changed")

    if config["warmup_observations"] != 30:

        raise ValueError("Warm-up configuration changed")

    return config


def freeze():

    FROZEN_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    if FROZEN_CONFIG.exists() or MANIFEST.exists():

        config = load_frozen()

        if sha256_file(SOURCE) != sha256_file(FROZEN_CONFIG):

            raise RuntimeError(
                "Original champion differs from frozen config"
            )

        return config

    config = validate_config(
        json.loads(SOURCE.read_text())
    )

    FROZEN_CONFIG.write_bytes(
        SOURCE.read_bytes()
    )

    manifest = {

        "config_id": config["config_id"],

        "sha256": sha256_file(FROZEN_CONFIG),

        "frozen": True,

        "deployment_approved": False
    }

    MANIFEST.write_text(
        json.dumps(manifest, indent=4)
    )

    return config


def load_frozen():

    manifest = json.loads(
        MANIFEST.read_text()
    )

    if sha256_file(FROZEN_CONFIG) != manifest["sha256"]:

        raise RuntimeError(
            "Frozen configuration integrity check failed"
        )

    config = json.loads(
        FROZEN_CONFIG.read_text()
    )

    return validate_config(config)


if __name__ == "__main__":

    config = freeze()

    print("Champion:", config["champion"])

    print("Configuration ID:", config["config_id"])

    print("SHA256:", sha256_file(FROZEN_CONFIG))

    print("Configuration frozen successfully.")
