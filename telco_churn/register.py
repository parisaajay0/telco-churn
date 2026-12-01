"""Register the selected logged pipeline and give it the alias 'candidate'."""

import sys

import mlflow
from mlflow import MlflowClient

TRACKING_URI = "http://127.0.0.1:5000"
NAME = "telco-churn"
ALIAS = "candidate"


def main() -> None:
    model_uri = sys.argv[1]
    mlflow.set_tracking_uri(TRACKING_URI)
    version = mlflow.register_model(model_uri, NAME)
    client = MlflowClient()
    client.set_registered_model_alias(NAME, ALIAS, version.version)
    aliased = client.get_model_version_by_alias(NAME, ALIAS)
    print("Registered model:", NAME)
    print("Version:         ", version.version)
    print("Alias:           ", ALIAS, "-> version", aliased.version)


if __name__ == "__main__":
    main()