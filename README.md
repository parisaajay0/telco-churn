# Telco Churn

<a target="_blank" href="https://cookiecutter-data-science.drivendata.org/">
    <img src="https://img.shields.io/badge/CCDS-Project%20template-328F97?logo=cookiecutter" />
</a>

A short description of the project.

## Project Organization

```
├── LICENSE            <- Open-source license if one is chosen
├── Makefile           <- Makefile with convenience commands like `make data` or `make train`
├── README.md          <- The top-level README for developers using this project.
├── data
│   ├── external       <- Data from third party sources.
│   ├── interim        <- Intermediate data that has been transformed.
│   ├── processed      <- The final, canonical data sets for modeling.
│   └── raw            <- The original, immutable data dump.
│
├── docs               <- A default mkdocs project; see www.mkdocs.org for details
│
├── models             <- Trained and serialized models, model predictions, or model summaries
│
├── notebooks          <- Jupyter notebooks. Naming convention is a number (for ordering),
│                         the creator's initials, and a short `-` delimited description, e.g.
│                         `1.0-jqp-initial-data-exploration`.
│
├── pyproject.toml     <- Project configuration file with package metadata for 
│                         telco-churn and configuration for tools like black
│
├── references         <- Data dictionaries, manuals, and all other explanatory materials.
│
├── reports            <- Generated analysis as HTML, PDF, LaTeX, etc.
│   └── figures        <- Generated graphics and figures to be used in reporting
│
├── requirements.txt   <- The requirements file for reproducing the analysis environment, e.g.
│                         generated with `pip freeze > requirements.txt`
│
├── setup.cfg          <- Configuration file for flake8
│
└── telco-churn   <- Source code for use in this project.
    │
    ├── __init__.py             <- Makes telco-churn a Python module
    │
    ├── config.py               <- Store useful variables and configuration
    │
    ├── dataset.py              <- Scripts to download or generate data
    │
    ├── features.py             <- Code to create features for modeling
    │
    ├── modeling                
    │   ├── __init__.py 
    │   ├── predict.py          <- Code to run model inference with trained models          
    │   └── train.py            <- Code to train models
    │
    └── plots.py                <- Code to create visualizations
```
## TP02 and TP03: training, tracking and inference

### Setup
    uv sync

Place the original CSV at `data/raw/telco.csv` (it is not stored in Git).

### TP02: train without tracking
    uv run python -m telco_churn.train
    uv run python -m telco_churn.predict
    uv run python -m telco_churn.checks

Writes `models/pipeline.joblib`, `models/metadata.json` and `reports/comparison.csv`.

### TP03: MLflow tracking and registry
Terminal 1 (keep it running, from the project root):

    uv run mlflow server --host 127.0.0.1 --port 5000 --backend-store-uri sqlite:///mlflow.db --artifacts-destination ./mlartifacts

Terminal 2:

    uv run python -m telco_churn.train_tracked
    uv run python -m telco_churn.register models:/<logged model URI printed by training>
    uv run python -m telco_churn.predict_registered

The UI is at http://127.0.0.1:5000. Commit your changes before the final training
run, because each run records the Git commit and whether the tree was dirty.

### Where tracking data is stored
- `mlflow.db`: run metadata, parameters, metrics, tags, dataset records and the
  model registry (names, versions, aliases).
- `mlartifacts/`: model files, confusion matrices and `provenance.json`.

Both are local and are excluded from Git. Always restart the server from the
project root with the same command, or the runs will not be found.

### Recovering the selected model
The registered model is `telco-churn`, alias `candidate`. With the server running:

    mlflow.sklearn.load_model("models:/telco-churn@candidate")

`telco_churn.predict_registered` does this without calling `fit`.

### Limitations
A run ID or local model URI is not enough for a classmate on another machine.
They also need `mlflow.db`, `mlartifacts/`, the same code, the locked
environment (`uv.lock`) and the original CSV (the hash identifies it but does
not store it). Sharing a team server or exporting the artifacts is future work.
Results come from one split, so differences between candidates are not proven
to be significant. The test set was not used.
--------
