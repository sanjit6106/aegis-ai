from pathlib import Path

import pytest
import yaml

from src.streaming.kafka import brokers

ROOT = Path(__file__).resolve().parents[1]


def test_minimal_container():
    api = yaml.safe_load((ROOT / "compose.yaml").read_text())["services"]["api"]
    assert api["ports"] == ["127.0.0.1:8000:8000"]
    assert api["read_only"] and api["cap_drop"] == ["ALL"]
    mounts = [v for v in api["volumes"] if isinstance(v, dict)]
    assert len(mounts) == 3 and all(v["read_only"] for v in mounts)
    dockerfile = (ROOT / "Dockerfile").read_text()
    assert "USER 10001:10001" in dockerfile
    assert "COPY . " not in dockerfile
    assert (ROOT / ".dockerignore").read_text().startswith("**\n")


def test_private_services(monkeypatch):
    stack = yaml.safe_load((ROOT / "compose.services.yaml").read_text())
    services = stack["services"]
    assert all("ports" not in item for item in services.values())
    assert services["postgres"]["environment"]["POSTGRES_PASSWORD_FILE"].startswith("/run/secrets/")
    monkeypatch.setenv("AEGIS_KAFKA_BOOTSTRAP_SERVERS", "kafka:9092")
    monkeypatch.delenv("AEGIS_COMPOSE_NETWORK", raising=False)
    with pytest.raises(ValueError):
        brokers()
    monkeypatch.setenv("AEGIS_COMPOSE_NETWORK", "1")
    assert brokers() == "kafka:9092"


def test_database_password_file_missing(tmp_path, monkeypatch):
    from src.persistence.postgres import PostgresDatabase
    monkeypatch.setenv("AEGIS_PG_PASSWORD_FILE", str(tmp_path / "missing"))
    with pytest.raises(FileNotFoundError):
        PostgresDatabase("postgresql://localhost/unreachable")
