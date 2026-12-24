# PredictIQ — Intelligent Predictive Maintenance

**Train, compare, validate, explain, and serve a machine-failure classifier.** An end-to-end machine learning portfolio application with genuine model training, evaluation, and local FastAPI inference. No LLM, no paid API, no Ollama required.

PredictIQ answers a narrow question: given the six available operational measurements, does the trained classifier flag this record as a potential failure? Its output is an **uncalibrated score**, not a safety-certified decision or a prediction of when a machine will fail.

## Dashboard preview

![PredictIQ overview with measured holdout results](docs/screenshots/overview.png)

[Prediction screenshot](docs/screenshots/prediction.png) · [Mobile dashboard screenshot](docs/screenshots/mobile.png)

## Highlights

- Original public UCI AI4I 2020 dataset (10,000 published synthetic observations, 339 failure labels), packaged with attribution.
- Chronological 60%/20%/20% partitions and expanding-window cross-validation, train-fold-only preprocessing, class weights, a baseline and explicit leakage exclusions.
- Logistic Regression, Random Forest and XGBoost tuned against average precision across four expanding training folds.
- F2-based threshold selected on validation only; fixed threshold evaluated against the final holdout.
- Actual selected-model joblib artifact; single and batch inference with FastAPI, validated sensor inputs, per-record SHAP contributions, range warnings, downloadable batch CSV.
- Dashboard with confusion matrix, measured performance, model comparison, hyperparameter trials, EDA and global SHAP.
- MLflow local experiment tracking (no telemetry), reproducible training, automated tests, Docker and Windows commands.

## Start locally (Windows, Python 3.11 or 3.12)

1. Extract the ZIP to a folder on D: (for example D:\PredictIQ).
2. Open **Command Prompt** inside the extracted PredictIQ folder (the one containing Setup.ps1).
3. Run:

```bat
powershell -ExecutionPolicy Bypass -File .\Setup.ps1
powershell -ExecutionPolicy Bypass -File .\Start.ps1
```

4. Open http://localhost:8012. Keep the server window open. The supplied fitted model loads immediately; you do not need to train first.

This installs the pinned CPU dependencies in the project's own .venv. For a smaller serving-only setup: create a venv and install requirements.txt instead of requirements-dev.txt. No account, API key or Docker needed. Initial dependency setup requires internet, but serving and training use local files.

If port 8012 is occupied, run from the folder:

```bat
.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8013
```

Open http://localhost:8013 instead. Do not stop unrelated projects.

## Docker alternative

Start Docker Desktop (wait until engine is ready), then from the same project folder:

```bat
docker compose up --build
```

Open http://localhost:8012. The container includes only serving code/artifacts. Stop with Ctrl+C or docker compose down. Docker is optional and the image build has not been independently executed in the authoring environment.

## Reproduce the ML work

```bat
powershell -ExecutionPolicy Bypass -File .\Train.ps1
powershell -ExecutionPolicy Bypass -File .\Test.ps1
```

Training writes a fresh model, metrics, plots, holdout scores and MLflow runs to artifacts/retrained, leaving the bundled release untouched. The included dataset is the original public UCI CSV. On Linux/macOS, install requirements-dev.txt in a virtual environment and run python -m ml.train --out artifacts/retrained; start with python -m uvicorn app.main:app --host 127.0.0.1 --port 8012. The tested runtime was Python 3.12; model dependencies are pinned for Windows Python 3.11/3.12.

To serve your newly trained model, in **PowerShell**:
```powershell
$env:PREDICTIQ_ARTIFACTS = (Resolve-Path .\artifacts\retrained).Path
& .\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8012
```
For the original release, clear that environment variable before starting.

**MLflow:** the bundled report includes each actual run ID, fold scores, hyperparameters and validation/test metrics. The portable export in docs/mlflow_runs.json is produced from the actual tracking store. Retraining records fresh MLflow file-store runs under artifacts/retrained/mlruns. To view those in the MLflow UI, optionally install the matching full MLflow package in the same venv (requires internet):
```powershell
& .\.venv\Scripts\python.exe -m pip install mlflow==3.4.0
$env:MLFLOW_DISABLE_TELEMETRY = "true"
& .\.venv\Scripts\python.exe -m mlflow ui --backend-store-uri .\artifacts\retrained\mlruns --host 127.0.0.1 --port 5001
```
Open http://localhost:5001. Training uses a file store, not a hosted tracking server.

## Architecture

```mermaid
flowchart LR
    CSV["UCI AI4I CSV"] --> SPLIT["Ordered split: 60/20/20"]
    SPLIT --> CV["Train: expanding CV + tuned pipelines"]
    CV --> SELECT["Select model by training CV AP"]
    SELECT --> VAL["Validation: choose F2 alert threshold"]
    VAL --> TEST["Final holdout: evaluate fixed model/threshold"]
    SELECT --> MODEL["Trusted fitted model"]
    VAL --> MODEL
    TEST --> REPORT["Metrics, plots, MLflow export"]
    MODEL --> API["FastAPI: single / batch"]
    API --> SHAP["TreeSHAP + range warnings"]
    API --> UI["PredictIQ dashboard"]
    REPORT --> UI
    SHAP --> UI
```

## Dataset and leakage prevention

- Dataset source: [UCI AI4I 2020 Predictive Maintenance Dataset](https://doi.org/10.24432/C5HS5C), CC BY 4.0, original CSV in data/ai4i2020.csv. **Synthetic industry-inspired dataset**, not actual plant telemetry.
- Features: product quality type (L/M/H), air temperature (K), process temperature (K), rotational speed (rpm), torque (N·m), tool wear (minutes).
- Derived features: temperature gap, shaft power approximation (rotational speed × 2π/60 × torque), and wear × torque. These use only sensor values available at inference.
- Excluded: UDI, Product ID, Machine failure target, and TWF/HDF/PWF/OSF/RNF failure labels. Those failure labels are post-outcome information and would leak the answer.
- Row order by UDI provides a sequence proxy. First 6,000 train (255 failures), next 2,000 validation (45), last 2,000 test (39). Expanding TimeSeriesSplit(4) on first 6,000.
- Numerical median imputation + scaling, category imputation + one-hot encoding. Steps are fitted inside each fold, not on the full dataset.
- Class weights in Logistic Regression and Random Forest; XGBoost scale_pos_weight computed separately for each fold. No synthetic oversampling or test contamination.
- Fixed seed 42. Average precision is the selection metric because failure is rare; F2 gives recall greater weight than precision. The dummy prior baseline uses threshold 0.5. Other models' thresholds maximize F2 on validation.

## Measured results

| Model | Train CV AP | Test AP | ROC-AUC | Precision | Recall | F1 | F2 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Dummy baseline | 0.046 | 0.019 | 0.500 | 0.000 | 0.000 | 0.000 | 0.000 |
| Logistic Regression | 0.441 | 0.395 | 0.895 | 0.400 | 0.359 | 0.378 | 0.366 |
| Random Forest | 0.678 | 0.767 | 0.950 | 0.824 | 0.718 | 0.767 | 0.737 |
| XGBoost (selected) | 0.700 | 0.776 | 0.955 | 0.491 | 0.718 | 0.583 | 0.657 |

Selected **XGBoost** with threshold **0.4631**. On the final 2,000 rows: 1,932 true negatives, 29 false positives, 11 false negatives and 28 true positives. Test accuracy 98.0%, recall 71.8%, precision 49.1%.

The test holdout has only 39 positive labels. Results are useful for a portfolio case study, not evidence of production reliability. Random Forest achieves a higher held-out F1/F2 than XGBoost, despite XGBoost winning the pre-specified training cross-validation AP criterion. We do not switch the deployed winner based on test data; that would make the holdout part of model selection. A future iteration could pre-register an F2- or cost-based selection criterion and use fresh unseen data. Accuracy is misleading with this imbalance: predicting normal for all rows achieves approximately 98% accuracy but detects no failures.

XGBoost natively computes exact TreeSHAP using pred_contribs; values add to its raw margin (log-odds). Logistic/RF alternative explainers use SHAP's LinearExplainer/TreeExplainer. Global SHAP values use a deterministic sample of 200 held-out rows; local contributions use exactly the same preprocessing as inference. Scores are not calibrated failure probabilities, and SHAP does not prove causality.

## API

Open the generated Swagger documentation at http://localhost:8012/docs.

| Endpoint | Purpose |
|---|---|
| GET /api/v1/health | Model readiness & checksum |
| GET /api/v1/report | Actual model evaluation, dataset, splits and examples |
| GET /api/v1/curves | Precision–recall and ROC coordinates |
| POST /api/v1/predict | One record, TreeSHAP contributions, score, threshold, range warning |
| POST /api/v1/batch | Up to 200 validated records |
| POST /api/v1/batch/csv | CSV text in JSON, validates headers/rows |
| GET /api/v1/template.csv | Download input schema/example |

Example request to POST /api/v1/predict:
```json
{"type":"M","air_temperature":300,"process_temperature":310,"rotational_speed":1500,"torque":40,"tool_wear":85}
```

The API returns predictions, threshold, alert flag, range warnings, latency and SHAP in the model's appropriate output space. Range warnings flag measurements outside training extrema, not statistically verified drift. CSV batching excludes explanations for efficiency. No authentication or multi-tenant storage is implemented; bind to localhost for portfolio use. The API never accepts uploaded model artifacts. Only load trusted local joblib files.

## Demo walkthrough

1. Show the measured overview and confusion matrix.
2. Open **Risk prediction**, load the first held-out normal record, click Analyze.
3. Load the first held-out failure record and analyze. Review different contributions. These are illustrative examples, not an accuracy benchmark.
4. Use **Batch analysis**, download the CSV template, upload it and export the results.
5. Show **Model evaluation** and compare the models and hyperparameter trials.
6. Show the dataset page, chronological split, EDA plots and explain why failure labels were excluded.

## Project structure

```text
app/                    FastAPI schemas, model service, routes
ml/                     feature pipeline, tuning, evaluation, SHAP, plotting
artifacts/
  model.joblib          fitted XGBoost pipeline from the measured run
  reports/              metrics, curves, held-out predictions, EDA plots
data/                   original dataset, attribution & input template
docs/                   case study, interview guide, test report, MLflow run export
static/                 responsive web interface (HTML/CSS/JS)
tests/                  leakage, split, threshold, real model, SHAP, API tests
scripts/                live HTTP / optional browser smoke checks
.github/workflows/ci.yml test workflow for GitHub
```

## Limitations

- This is a current-record failure classifier on a published synthetic dataset. It is not a time-to-failure or remaining-useful-life model. UDI is not a timestamp.
- No real factory validation, no calibration study, no asset groups, no external test cohort and no automated drift monitoring. Threshold selection prioritizes F2 on this dataset; actual maintenance costs were not modeled.
- False negatives and false positives are real. Flagging is experimental; never use the system as a sole basis for operating safety-critical equipment.
- Local single-process deployment is intentionally simple; no authentication, audit-grade persistence, alert integrations or production SLA. GitHub CI and Docker are configured but not claims of successful remote deployment.
- Dashboard and evaluation figures are generated from measured outputs; no fabricated model metrics.

**Built as an AI-assisted portfolio project by Ashvini Sanjaykumar Mali.** Learn and verify each component before presenting it in an interview.
