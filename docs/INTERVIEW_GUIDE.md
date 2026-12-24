# PredictIQ interview guide — simple English

## 30-second explanation

PredictIQ is a machine learning application that classifies a machine's operating condition using six sensor and product measurements. It uses a published UCI benchmark with 10,000 synthetic records. I worked with AI coding assistance to build and understand a reproducible training pipeline, compare four models, evaluate the winner on a chronological holdout and build a FastAPI dashboard with explainable predictions. I can explain the data split, leakage prevention, metrics, model choice, threshold and limitations. The system runs locally without calling an LLM.

## 90-second project story

The problem is deciding when current readings should be flagged for inspection. Failures are rare: 339 of 10,000 records. A model that always predicts normal can look accurate but misses all failures. I used only features known at prediction time: product type, temperatures, speed, torque and tool wear. I removed IDs and all failure-mode labels because they would give away the target. I derived temperature difference, approximate mechanical power and wear × torque.

I sorted by UDI, used the first 60% for training, the next 20% for validation and the last 20% for test. Inside training I used four expanding-window cross-validation folds. I compared a dummy baseline, weighted Logistic Regression, Random Forest and XGBoost. XGBoost achieved the best mean CV average precision, approximately 0.700, so it was selected without looking at the test scores. The alert threshold of roughly 0.463 was chosen using validation F2. On the 2,000-record holdout, the model achieved about 0.776 average precision, 0.955 ROC-AUC, 71.8% recall, 49.1% precision, and 0.583 F1. It caught 28 of 39 actual failure records and missed 11. Random Forest actually had better test F1 and precision, which I report rather than change the selected model using test results.

The fitted preprocessing and classifier are saved together in a model artifact. FastAPI provides single and batch inference. Native XGBoost TreeSHAP shows which features increased/decreased the model's output and the dashboard shows actual results. MLflow tracks local experiments. This is a portfolio benchmark on synthetic data, not a production safety tool or future failure forecasting model.

## Core concepts you must understand

### 1. Supervised learning
We have rows with input measurements (X) and a known label (y = Machine failure, 0 or 1). The estimator learns from examples with known labels. This is binary classification. Regression predicts a continuous number. Clustering groups unlabeled data.

### 2. Train, validation, test
Training teaches model parameters. Cross-validation inside training compares hyperparameters/models. Validation selects the decision threshold. The test set is held aside to estimate generalization. In this project each split is ordered by UDI, not randomly shuffled. UDI is a sequence proxy; no timestamps are available. Preprocessing is fitted only on each training fold so validation and test do not leak statistics.

### 3. Data leakage
Leakage occurs when the model gets information unavailable when it would make predictions. TWF/HDF/PWF/OSF/RNF are failure-mode labels, so passing them to the model gives away the target. Machine failure and identifiers are also excluded. If the train/test split were created after fitting an imputer or scaler on all data, that would also leak information.

### 4. Feature engineering
Temperature gap = process temperature minus air temperature. Shaft power (W) ≈ torque (N·m) × rotational speed (rpm) × 2π / 60. Wear × torque is an interaction feature. Feature engineering may expose relationships to the model. It does not guarantee that relationships are causal.

### 5. Data preprocessing
Median imputation replaces missing numeric values with training medians, and most-frequent imputation handles categories. The original data have no missing values, but these transformations make reuse more robust. Scaling standardizes numerical features and helps Logistic Regression. One-hot encoding transforms L/M/H into indicator columns. Using a single Scikit-learn pipeline ensures the same transformations at training and inference.

### 6. Logistic Regression
A linear classifier that models log-odds and maps them through a sigmoid. Despite its name it is used for classification. Its strengths are simplicity and interpretability; it cannot naturally capture every nonlinear failure interaction. Class weights increase the cost of misclassified rare positives.

### 7. Random Forest
Many decision trees trained using bootstrap samples and random feature subsets. The votes/probabilities are combined. It reduces variance compared with one tree and can capture nonlinear interactions. Important knobs include depth, minimum samples per leaf and number of trees. Class-balanced sampling/weighting helps with imbalance.

### 8. XGBoost
Gradient boosting builds trees sequentially, learning to reduce errors from earlier trees using gradient information. Depth and regularization control complexity; learning rate controls how much each tree contributes. scale_pos_weight gives the minority class more weight. It often works well on tabular data. It was selected because of its training CV AP, not simply because XGBoost is popular.

### 9. Hyperparameters vs learned parameters
Hyperparameters (tree depth, C, min samples per leaf, min child weight) are chosen by the developer via validation/CV. Parameters are fitted from the data (tree splits or regression coefficients). We evaluated 1 baseline, 3 logistic, 6 RF and 4 XGBoost parameter combinations across 4 expanding chronological folds.

### 10. Class imbalance and baseline
There are 339 failures and 9,661 normal rows. The dummy baseline predicts according to the training class prior but alerts on none at 0.5. Its test accuracy is 98.05%, but recall is 0.0. This motivates average precision, recall and F1/F2 instead of accuracy alone.

### 11. Confusion matrix
Actual/predicted failure: true positive (TP), correctly flagged. True negative (TN), normal and not flagged. False positive (FP), normal but flagged. False negative (FN), missed failure. Selected holdout: TN=1932, FP=29, FN=11, TP=28.

- Precision = TP/(TP+FP) = 28/57 = 49.1%. Of the flagged records, how many actually failed?
- Recall = TP/(TP+FN) = 28/39 = 71.8%. Of the failure records, how many were flagged?
- F1 = 2 × precision × recall / (precision + recall) ≈ 0.583.
- F2 gives recall more weight than precision. Validation threshold maximized F2.
- Accuracy = (TP+TN)/2000 = 98.0%. Do not lead with this number because of rare failures.

### 12. ROC-AUC vs average precision
ROC-AUC summarizes ranking of positives above negatives over thresholds. Average precision summarizes the precision–recall trade-off and is useful when positives are rare. AP of a non-informative constant baseline equals the prevalence on the test set (0.0195). Our selected model's AP is 0.776. AUC=0.955 does not mean 95.5% of failures are found. At the actual threshold recall is 71.8%.

### 13. Threshold and probabilities
The estimator outputs a score from 0 to 1. We classify failure when score >= 0.4631. Lowering threshold generally increases recall at the cost of more false positives. Class weights change the score distribution and no calibration study was performed, so don't call the score a trustworthy physical failure probability. We optimized threshold on validation data only.

### 14. SHAP
SHAP attributes a model output to input features. In XGBoost, exact TreeSHAP uses the fitted tree structure. Each contribution, plus a baseline, sums to the model's raw log-odds output (then sigmoid gives the score). Positive contribution raises the failure output, negative lowers it. Global importance averages absolute contributions across 200 holdout examples. Correlated features can share influence; importance is not proof of cause.

### 15. Model serving and MLOps
A fitted pipeline + metadata is saved using joblib. FastAPI validates request types/ranges with Pydantic, applies fitted steps and returns score/flag/SHAP. Batch uses one matrix call and omits per-record explanations for efficiency. A checksum detects accidental artifact modification. Joblib is unsafe for untrusted uploads, so only the bundled trusted artifact is read. MLflow logs experiment settings and measured metrics locally. Docker defines a reproducible serving environment; CI defines automated tests.

## Advanced interviewer questions

**Why not do a random split?** There is ordered structure in the synthetic data. An ordered holdout is a more conservative test of distribution differences and avoids mixing future-ordered rows with training. UDI is not a time stamp; I cannot claim real future forecasting.

**Why did you choose XGBoost if RF achieved a better F1?** Selection rules were fixed before looking at holdout metrics: maximum average precision in training-only CV. RF has higher test F1. If the real business objective were fewer unnecessary inspections or higher F2, I would tune the criterion on development data and collect a new holdout rather than choose based on this test.

**What would you improve?** Get real timestamped multi-machine data, define failure horizon (e.g. next N hours), use grouped chronological splits, calibrate scores with a separate calibration set, choose thresholds using maintenance cost, retrain across asset types, monitor feature and performance drift, investigate failure misses and test on an external cohort. Deploy only after domain safety validation.

**Why not use SMOTE?** We used only fold-specific class weighting; oversampling could introduce unrealistic sensor combinations. If testing SMOTE, apply it inside each training fold only, never before splitting.

**How do you know the model works in the application?** Tests recompute all selected holdout scores from the bundled model, check matrix and threshold against actual report, test SHAP additivity, compare single versus batch, validate CSVs and errors, and check API/UI assets via HTTP. A live API smoke run exercises both example records. The dashboard is local and there is no guarantee of industrial performance.

**What did you personally build?** Be honest. This project was generated and tested with AI coding assistance; explain the parts you have actually reviewed, run, modified and verified. You should not claim independent authorship of every line or production deployment.

## Practice checklist
- Run Setup, Start, Test and Train yourself.
- Explain every feature and why the failure-mode indicators are forbidden.
- Recalculate precision, recall and F1 from the confusion matrix without notes.
- Try both holdout examples and explain their SHAP values.
- Compare AP, precision, recall, and F2 for RF vs XGBoost.
- Describe one concrete improvement using new unseen data.
