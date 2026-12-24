# PredictIQ release verification

## Training

- Original UCI AI4I data: 10,000 rows, 339 failures; official archived CSV included and hashed.
- Four candidate families: prior dummy, Logistic Regression, Random Forest, XGBoost; 14 parameter combinations across 4 expanding training folds. Each family was refit on the 6,000 training rows after tuning; thresholds selected on 2,000 validation rows.
- Best training CV AP: XGBoost ~0.7005. Holdout AP 0.775936, ROC-AUC 0.954550, precision 0.491228, recall 0.717949, F1 0.583333, F2 0.657277. Fixed threshold 0.4630947.
- Confusion counts: TN 1932, FP 29, FN 11, TP 28.
- XGBoost native exact TreeSHAP used after identifying SHAP 0.49.1's incompatibility with XGBoost 3.1's vector base score. Automated additivity test confirms raw margin and score agreement.
- MLflow telemetry explicitly disabled before import. Four completed local run records exported directly from MLflow with machine-local paths removed.

## Automated checks
**34 passed** with one dependency deprecation warning (Starlette TestClient / AnyIO alias); no test failures. Tests cover real data and checksum, feature leakage, fold ordering, threshold recomputation, exact saved holdout scores, SHAP additivity, MLflow export, model selection, health, API validation, extrapolation warnings, batch/single equality, valid/invalid CSV, batch limits, reports and dashboard assets.

## Actual live HTTP smoke
Server run through Uvicorn on localhost port 8012:
- Health and real report loaded.
- First held-out normal example: score 0.0183, not flagged.
- First held-out failure example: score 0.9866, flagged.
- Batch matched two records.
- No external inference API.

These examples demonstrate the flow, not overall detection performance.

## Actual browser smoke
Real headless Chromium + Playwright against the local server:
- Overview loaded all real metrics and selected model.
- Loaded two held-out examples, executed predictions and confirmed SHAP and session history.
- CSV template uploaded, two records processed and export downloaded.
- Model evaluation showed four model rows and expanded hyperparameter trials.
- Dataset/EDA rendered, mobile viewport had no document overflow.
- Zero JavaScript page errors.
- Desktop overview, prediction and mobile screenshots included in docs/screenshots. Visual inspection identified a misleading baseline line in the PR plot; replaced with a prevalence reference and step curves, reran browser checks.

## Environment
Linux authoring workspace, Python 3.12.16; NumPy 2.2.6, Pandas 2.2.3, Scikit-learn 1.7.2, SciPy 1.15.3, XGBoost 3.1.3, SHAP 0.49.1, Numba 0.61.2, MLflow 3.4.0, FastAPI 0.115.14. Python 3.11 Windows xgboost-cpu wheel availability verified, but installation/execution on the user's Windows laptop is not independently verified. Dockerfile, Compose and CI are configured, but Docker build and remote CI were not run.

## Release scope
Portfolio implementation. Synthetic benchmark and limited holdout; no production factory validation, safety certification, probability calibration, live factory integration, authentication, or production deployment. Model quality is represented by actual held-out metrics, not by automated-test count.
