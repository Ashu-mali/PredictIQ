# PredictIQ: Intelligent Predictive Maintenance

**Role:** AI/ML student · AI-assisted full-stack model development and evaluation  
**Focus:** supervised ML, tabular imbalanced classification, explainability, deployment  
**Tools:** Python, Pandas, Scikit-learn, XGBoost, SHAP, MLflow, FastAPI, HTML/CSS/JS, Docker

## Problem
A monitoring dashboard that flags operating conditions associated with current machine failure. Failure labels are rare, so a high overall accuracy can hide a model that never finds a failure.

## Data and objective
The published AI4I 2020 UCI dataset contains 10,000 synthetic industry-inspired observations (339 failure). Only six available product/sensor measurements are used. Failure-mode labels and IDs are excluded. Objective: classify the current record, not predict a future failure date. Data source/license: [UCI, DOI 10.24432/C5HS5C](https://doi.org/10.24432/C5HS5C), CC BY 4.0.

## Process
1. Validate the original dataset; examine distributions and class imbalance.
2. Split chronologically by UDI: 6,000 training, 2,000 validation, 2,000 test.
3. Engineer temperature gap, power and wear × torque.
4. Fit preprocessing inside each of four expanding training folds.
5. Compare prior dummy, Logistic Regression, Random Forest, and XGBoost; tune class-weighted pipelines. Use CV average precision for selection.
6. Select validation threshold by F2. Evaluate locked model/threshold on the last 2,000 rows.
7. Package real fitted pipeline, actual metrics and native TreeSHAP explanations; serve through FastAPI and local dashboard.

## Results
Selected XGBoost by training CV AP = 0.7005.

| Metric | Held-out result |
|---|---:|
| Average precision | 0.7759 |
| ROC-AUC | 0.9545 |
| Recall | 71.8% |
| Precision | 49.1% |
| F1 | 0.5833 |
| F2 | 0.6573 |
| Actual failures detected | 28 / 39 |
| False negatives | 11 |
| False positives | 29 |

Dummy baseline has ~98.05% accuracy but **zero recall**, illustrating why accuracy is insufficient. Random Forest had higher test F1 and F2. The selection was not changed after examining test metrics. These are finite-sample benchmark results on synthetic data, not a production accuracy claim.

## Interface
- Overview with actual test metrics, matrix and feature attribution.
- Single sensor inference with input validation and SHAP.
- Batch CSV with downloadable scores and flags.
- Model evaluation and hyperparameter trial evidence.
- Dataset analysis and methodological limitations.

## Key engineering decisions
- One fitted Scikit-learn pipeline prevents inconsistent preprocessing.
- Rare event metrics and validation threshold prioritize recall without disguising FP/FN trade-offs.
- Native TreeSHAP provides additive explanations in raw log-odds.
- Model checksum, typed inputs and bounded batch requests.
- Local MLflow logs with telemetry disabled; no paid model or external inference API.

## Lessons and future work
Synthetic data can validate the implementation but not plant reliability. Improve with real timestamped grouped machine histories, a future prediction horizon, a separate calibration set and newly collected external test cohort. Derive operational threshold from actual inspection/failure costs. Add production-grade authentication, monitoring and safety processes only then.

## Resume bullets (use after reviewing and running yourself)
- Developed an AI-assisted end-to-end predictive maintenance benchmark using 10,000 UCI AI4I synthetic records; engineered sensor features and compared class-weighted Logistic Regression, Random Forest and XGBoost with chronological CV.
- Evaluated selected XGBoost on a separate 2,000-record holdout (AP 0.776, ROC-AUC 0.955, 28/39 failures detected) and deployed local single/batch FastAPI inference with TreeSHAP explanations and experiment tracking.

Avoid claiming production deployment, actual factory results, future-failure forecast accuracy or unaided authorship.
