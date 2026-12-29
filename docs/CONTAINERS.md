# Local container guide

Use a Linux container engine with Docker Compose v2 and access to the project
directory. The image builds the React dashboard and installs CPU PyTorch.
It runs one API worker as UID 10001. The build excludes local databases,
secrets, weights and raw telemetry.

## Start a local replay environment

Check that the following read-only inputs exist on the host.

- `data/raw/smd/{train,test,test_label}/` with the corresponding machine files
- `models/anomaly_v2/heldout/` with the original frozen configuration, manifest and machine artifacts
- `reports/anomaly_v2/heldout/final_results.json` from the frozen evaluation

```sh
docker compose config --quiet
docker compose build api
docker compose up -d api
docker compose ps
curl --fail http://127.0.0.1:8000/health/ready
```

Open [the local dashboard](http://127.0.0.1:8000/dashboard/). Start with
zero investigations. For LLM requests the host must make Ollama reachable
from the container via OLLAMA_BASE_URL. Keep it private. The API has a 2 GB
limit. Its host metrics reflect the container environment.

The root filesystem is read-only. Named volumes hold SQLite state and new
reports separately from host runs. Use `docker compose logs api` to inspect
failures and `docker compose down` to stop while retaining volumes.

## Optional PostgreSQL and Kafka

Stop the base stack first. Build the API image before using the overlay.
Create a unique password in the ignored data/state directory. Keep that
directory private and allow container UID 10001 to read the mounted secret.
The example refuses to overwrite a previous password.

```sh
mkdir -p data/state
( set -C && openssl rand -hex 32 > data/state/compose-postgres-password )
docker compose -f compose.yaml -f compose.services.yaml config --quiet
docker compose -f compose.yaml -f compose.services.yaml up -d
docker compose -f compose.yaml -f compose.services.yaml ps -a
docker compose -f compose.yaml -f compose.services.yaml down
```

The topic initializer should exit successfully before the API starts.
The consumer waits for API readiness. PostgreSQL and the single plaintext
Kafka broker have no published host ports. This setup assumes trusted local
containers. PostgreSQL initializes credentials on first volume creation.
Switching backends does not migrate SQLite records. Keep the original secret
for later restarts. See [service semantics](SERVICES.md) for delivery limits.

Both Compose configurations passed parsing. The CPU image passed a disposable
offline replay and API checks. PostgreSQL and Kafka were exercised by the host
integration suite. The complete Compose stack has not been started together.
