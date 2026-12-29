"""Verify and register all local machine-specific V2 bundles."""
from src.inference.model_registry_v2 import ModelRegistryV2, ROOT
from src.mlops.registry import register, release


def main():
    registry = ModelRegistryV2()
    verified = [release(machine, registry) for machine in registry.supported_machines]
    for entry in verified:
        print(entry["identity"]["machine"], register(ROOT, entry))


if __name__ == "__main__":
    main()
