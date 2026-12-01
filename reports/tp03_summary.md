# TP03 summary: tracking and registering the churn model with MLflow

## 1. Candidate comparison (validation set, same split, same six features)

| Run ID | Candidate | Validation AP | Validation recall | Validation F1 | Decision |
|---|---|---:|---:|---:|---|
| 4c5b19bc05b441fca867a4a1141ecbaa | forest-depth8 | 0.670 | 0.505 | 0.573 | **Selected** |
| 548e7473fc934a07ac36292d8b8faadb | logistic-C1 | 0.647 | 0.529 | 0.589 | Not selected |
| a55987a2c78447e5af5b8fabf4ded95a | tree-depth5 | 0.603 | 0.602 | 0.616 | Not selected |

Screenshot: `screenshots/comparison.png`

## 2. Selection reason

The primary metric, average precision on the validation set, was fixed before
looking at results. forest-depth8 has the highest value (0.670 against 0.647
and 0.603). The gap to logistic regression is small, so this is a classroom
comparison on one split and not proof of a significant improvement. The forest
has lower recall than the tree, but recall was not the selection metric. The
test set was never used.

Screenshot of the selected run (parameters, metrics, tags, training and
validation datasets): `screenshots/selected_run.png`

## 3. Identifiers

| Item | Value |
|---|---|
| Source run ID | 4c5b19bc05b441fca867a4a1141ecbaa |
| Logged model URI | models:/m-6a93a7168488467cb08e68df7406e7a0 |
| Registered model | telco-churn |
| Registered version | 1 |
| Alias | candidate -> version 1 |
| Git commit | 9fe78fb5f53d09781e191de958661832da99162c |
| Original CSV SHA-256 | 16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91 |

Screenshot of the registry: `screenshots/registry.png`

## 4. Fresh-process inference

Command (server running):

    uv run python -m telco_churn.predict_registered

The script resolves `models:/telco-churn@candidate`, loads the pipeline and
predicts the 5 reference customers without calling fit. The probabilities match
the originals saved at training time within a tolerance of 1e-6 (output:
`Agreement ... True`).

Loading in a new process is stronger evidence than predicting again in the
training session, because it proves that the saved model and its recorded
preprocessing are enough on their own. Nothing is taken from variables still in
memory.

If the alias later points to a new version, an already-loaded Python object does
not change. The model must be loaded again to pick up the new version.

## 5. Restart observation

With the server stopped, inference failed with a connection error
(ConnectionRefused on 127.0.0.1:5000), because the alias is resolved through the
tracking server. After restarting the server from the same folder with the same
command, runs, the registered model telco-churn version 1, the alias candidate
and the model files were all still available, and inference worked again.

## 6. What the stores preserve

- **mlflow.db (backend store)** keeps run metadata: parameters, metrics, tags,
  dataset records and the registry (model names, versions, aliases).
- **mlartifacts/ (artifact store)** keeps the files: the model files, the
  confusion matrix image and provenance.json.
- If the database survived but the model files were lost, runs and the registry
  would still list the model, but it could not be loaded.
- If only the model files survived, the model could be loaded from its folder,
  but the run, parameters, metrics and alias records would be missing.
- A colleague on another machine needs both mlflow.db and mlartifacts/ (or a
  shared tracking server), the same code repository, the same Python
  environment (uv.lock), and the original CSV, which is identified by its hash
  but not stored by it. A run ID or local model URI alone is not enough.