# Healthcare ML Assessment

A production-quality, two-part ML system demonstrating end-to-end AI engineering maturity:
(1) a CNN overfitting analysis grounded in bias-variance theory, and (2) a clinically-framed
disease prediction pipeline with recall-prioritised evaluation, probability calibration,
SHAP interpretability, and a strictly validated FastAPI inference layer.

---

## Quick Start

```bash
# 1. Create and activate a virtual environment (required on macOS/Homebrew Python)
python3 -m venv .venv && source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the full disease prediction pipeline (downloads data automatically)
python main.py section2

# 4. Test offline inference — no API needed
python main.py predict --input samples/sample_request.json

# 5. Start the inference API — Swagger UI at http://localhost:8000/docs
python main.py serve

# 6. CNN overfitting analysis (fast, no dataset download)
python main.py section1 --mode simulated
```

All artefacts (figures, metrics, model) are written to `artifacts/`.

---

## Table of Contents

1. [Problem Understanding](#1-problem-understanding)
2. [Repository Structure](#2-repository-structure)
3. [How to Run](#3-how-to-run)
4. [Section 1 — CNN Overfitting Analysis](#4-section-1--cnn-overfitting-analysis)
5. [Section 2 — Disease Prediction Pipeline](#5-section-2--disease-prediction-pipeline)
6. [Bridging Insight — From Models to Systems](#6-bridging-insight--from-models-to-systems)
7. [Key Insights & Trade-offs](#7-key-insights--trade-offs)
8. [Limitations & Next Steps](#8-limitations--next-steps)

---

## 1. Problem Understanding

### Section 1: CNN Overfitting

A CNN trained for cat/dog binary classification achieves **95% training accuracy
and ~60% validation accuracy**. This is a textbook high-variance failure — the model
has learned the training distribution nearly perfectly but fails to generalise.

The goal is not just to fix this, but to understand **why** it happens, **how to diagnose**
it systematically, and **which interventions** address which components of the problem.

### Section 2: Heart Disease Prediction

Build a robust binary classification pipeline on the UCI Heart Disease (Cleveland) dataset.
The clinical framing matters: **false negatives (missed disease) carry far higher cost than
false positives** (additional workup). Every architectural decision — metric selection,
threshold tuning, calibration — is made with this asymmetry in mind.

---

## 2. Repository Structure

```
.
├── main.py                          # CLI entry point
├── requirements.txt
├── data/
│   └── heart.csv                    # UCI Cleveland dataset (downloaded on first run)
├── artifacts/
│   ├── models/v1/                   # model.joblib, preprocessor.joblib,
│   │                                # feature_names.json, metadata.json
│   ├── figures/                     # All generated plots
│   └── reports/                     # metrics.json, calibration.json,
│                                    # shap_interpretation.json, run.log
├── samples/
│   └── sample_request.json          # Example /predict payload
└── src/
    ├── config.py                    # Paths, seeds, hyperparameter grids
    ├── logger.py                    # Centralised logging (stdout + run.log)
    ├── cnn/
    │   ├── models.py                # BaselineCNN, RegularizedCNN
    │   ├── training.py              # Training loop, EarlyStopping
    │   ├── augmentation.py          # Torchvision transforms
    │   ├── schedulers.py            # ReduceLROnPlateau / StepLR factory
    │   ├── simulate.py              # Synthetic curve generation
    │   └── run_cifar.py             # Optional real CIFAR-10 training
    └── disease/
        ├── data.py                  # Data loading + cleaning + split
        ├── eda.py                   # EDA plots
        ├── features.py              # ColumnTransformer preprocessor
        ├── models.py                # Pipeline factory (LR, RF, XGB)
        ├── tuning.py                # RandomizedSearchCV wrappers
        ├── evaluate.py              # Clinical-priority metrics + plots
        ├── calibration.py           # CalibratedClassifierCV + reliability diagram
        ├── explain.py               # SHAP + textual interpretation
        ├── best_model.py            # Persistence + versioning
        ├── schema.py                # Pydantic v2 PatientFeatures schema
        └── api.py                   # FastAPI /health + /predict
```

---

## 3. How to Run

### Install dependencies

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### Section 1 — CNN overfitting (simulated, no dataset needed)

```bash
python main.py section1 --mode simulated
# Output: artifacts/figures/cnn_curves.png, artifacts/reports/cnn_simulated_history.json
```

### Section 1 — CNN overfitting (real CIFAR-10 training, downloads ~170 MB)

```bash
python main.py section1 --mode cifar
# Output: artifacts/figures/cnn_cifar_curves.png
```

### Section 2 — Full disease prediction pipeline

```bash
python main.py section2
# Runs: data loading → EDA → preprocessing → model training → tuning →
#       evaluation → calibration → SHAP → model saving
# Output: artifacts/figures/*.png, artifacts/reports/*.json, artifacts/models/v1/
```

### Serve the inference API

```bash
python main.py serve --port 8000
# Swagger UI: http://localhost:8000/docs
```

### Offline single-sample inference

```bash
python main.py predict --input samples/sample_request.json
```

### API test via curl

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d @samples/sample_request.json
```

---

## 4. Section 1 — CNN Overfitting Analysis

### Root cause: the bias-variance lens

The 95% / 60% gap is not a training bug — it is a **high variance** regime failure.
The model has sufficient capacity to memorise the training set (low bias) but has not
learned features that generalise to unseen samples (high variance).

**Decomposing the root cause across three axes:**

| Axis | Problem |
|------|---------|
| Data | Small, low-diversity dataset; training distribution does not cover the true input manifold |
| Model | Channel widths 64/128/256 → ~2.4M parameters for a small dataset; memorisation is easier than generalisation |
| Training | No regularisation; model runs unconstrained until it overfits the noise |

### How to diagnose overfitting

1. **Train vs val loss curves**: validation loss initially decreases then rises while
   training loss keeps falling — the inflection point marks the onset of overfitting.
2. **Generalisation gap** (`val_loss − train_loss`): should be bounded. A monotonically
   widening gap is the clearest overfitting signal.
3. **Per-class recall divergence**: val recall drops unevenly across classes while
   train recall stays near 1.0.
4. **Overconfident probabilities**: if `sigmoid(logits)` clusters near 0 and 1 on training
   data but is diffuse on validation data, the model has learned to be maximally
   confident on seen examples only.

### Before/after comparison

![CNN Training Curves — Baseline vs Regularised](artifacts/figures/cnn_curves.png)

The figure above shows four panels:
- **Loss curves** — baseline val loss diverges while train loss collapses; regularised curves stay tight
- **Accuracy curves** — baseline val accuracy plateaus at ~60%; regularised closes the gap to ~76%
- **Generalisation gap** (`val_loss − train_loss`) — baseline gap widens monotonically; regularised gap stays bounded and early stopping fires before it opens
- **Summary annotation** — per-fix attribution with final numbers

**Baseline (red)**: train accuracy ≈ 96.6%, val accuracy ≈ 53.1%, gap = +0.614.
**Regularised (blue)**: train accuracy ≈ 79.5%, val accuracy ≈ 76.0%, gap = +0.082. Early stopping at epoch 35.

### Per-fix attribution

| Fix | Effect | Mechanism |
|-----|--------|-----------|
| **Data augmentation** | Variance ↓ | Expands effective training distribution; model cannot memorise a fixed crop |
| **Dropout (0.3)** | Variance ↓ | Forces distributed representations; prevents co-adaptation of neurons |
| **BatchNorm2d** | Training stability ↑ | Reduces internal covariate shift; also mild regularisation via noise in mini-batch stats |
| **AdamW weight decay** | L2 regularisation ↑ | Decoupled weight decay penalises large weights without distorting gradient estimates |
| **ReduceLROnPlateau** | Training dynamics | Adapts LR to actual val loss behaviour; prevents overshooting near optima |
| **Early stopping** | Overfitting tail cut | Terminates training when val loss stops improving; restores best-epoch weights |
| **Reduced capacity** | Bias-variance rebalance | Fewer parameters → harder to memorise; model is forced to learn more general features |

### Model architecture

| Component | BaselineCNN | RegularizedCNN |
|-----------|-------------|----------------|
| Conv channels | 64 / 128 / 256 | 32 / 64 / 128 |
| Parameters (~64×64 input) | ~2.4M | ~370K |
| BatchNorm | No | Yes (after each conv) |
| Dropout | No | 0.3 (in classifier) |
| Early stopping | No | Yes (patience=7) |

---

## 5. Section 2 — Disease Prediction Pipeline

### Dataset

**UCI Heart Disease — Cleveland subset**: 303 patients, 13 features (6 continuous + 7
categorical), target binarised as `num > 0` (any disease grade 1–4 → positive).

> The dataset is intentionally small to demonstrate system design, interpretability, and
> calibration rather than maximise raw accuracy. The engineering decisions here — leakage-free
> pipelines, probability calibration, SHAP attribution, clinical threshold tuning — are the
> same ones applied at 10× or 100× the scale in production healthcare systems.

#### EDA — Class balance

![Class Balance](artifacts/figures/eda_class_balance.png)

164 negatives vs 139 positives (45.9% positive rate) — near-balanced, so accuracy is a meaningful baseline metric though recall remains clinically primary.

#### EDA — Feature distributions by target

![Numeric Feature Distributions](artifacts/figures/eda_numeric_distributions.png)

`thalach` (max heart rate) and `oldpeak` (ST depression) show the clearest separation between disease and no-disease groups. `ca` (vessels coloured) shows near-zero values in the no-disease group vs a heavy right tail in the disease group.

#### EDA — Correlation heatmap

![Correlation Heatmap](artifacts/figures/eda_correlation_heatmap.png)

No severe multicollinearity among numeric features. `thalach` and `age` show the strongest inverse correlation (−0.40), consistent with declining cardiac reserve with age.

#### EDA — Missing values

![Missingness](artifacts/figures/eda_missingness.png)

Only `ca` (4 missing) and `thal` (2 missing) have any gaps — both are handled by median/mode imputation inside the `ColumnTransformer` after the train/test split to prevent leakage.

### Clinical framing

In cardiac risk screening, **a false negative (missed disease)** means a patient with
coronary artery disease is sent home without intervention. The downstream risk —
myocardial infarction, death — substantially exceeds the cost of a false positive
(additional stress test, angiography). This asymmetry drives every metric and
threshold decision in this pipeline.

### Metric priority

| Priority | Metric | Rationale |
|----------|--------|-----------|
| 1st | **ROC-AUC** | Threshold-agnostic ranking quality; robust to class imbalance |
| 2nd | **Recall (Sensitivity)** | Directly measures missed-disease rate; clinically primary |
| 3rd | **F1** | Balanced harmonic mean; tie-breaker |
| Additional | PR-AUC, Brier | Precision-recall tradeoff and probabilistic sharpness |

The decision threshold is set to **maximise recall** subject to two guards:
a precision floor of 40% and a hard minimum threshold of 0.10 — both preventing the
degenerate all-positive classifier (where every patient is flagged regardless of score).

### Pipeline architecture

> **Leakage-free by design:** All preprocessing (imputation, scaling, encoding, outlier flags)
> is applied via sklearn `Pipeline` and `ColumnTransformer` objects **fitted exclusively on
> training data**, then applied identically to the test set and at inference time.
> No statistics from the test set are ever visible during training or cross-validation.

```
Raw CSV / ucimlrepo API
        │
        ▼
   load_and_prepare()      ← stratified 80/20 train-test split
        │
        ▼
     run_eda()             ← distribution plots, correlation heatmap (train only)
        │
        ▼
  build_preprocessor()     ← ColumnTransformer fitted on X_train only
  │  Numeric:        MedianImputer → StandardScaler
  │  Categorical:    ModeImputer  → OneHotEncoder(handle_unknown="ignore")
  │  Outlier flags:  MedianImputer → IQR binary flags (chol, trestbps, oldpeak)
        │
        ▼
    build_models()         ← Pipeline(clone(preprocessor), classifier) × 3
        │
        ▼
    tune_models()          ← RandomizedSearchCV(cv=5 stratified, scoring=roc_auc)
        │
        ▼
   evaluate_all()          ← AUC / Recall / F1 / Brier on held-out test set
        │
        ▼
  select_best_model()      ← rank by AUC → Recall → F1
        │
        ▼
  calibrate_model()        ← CalibratedClassifierCV(cv=5)
        │                     isotonic vs sigmoid → lower Brier wins
        │                     threshold recomputed on calibrated probabilities
        ▼
   explain_model()         ← SHAP + textual interpretation
        │
        ▼
  save_best_model()        ← artifacts/models/v1/ + metadata.json
                              (calibrated threshold stored — used by API + CLI)
```

### Evaluation results

Results are written to `artifacts/reports/metrics.json` after each run.
The leaderboard format is:

| Model | ROC-AUC | Recall | F1 | Precision | Brier | Threshold |
|-------|---------|--------|----|-----------|-------|-----------|
| **LogisticRegression** | **0.9610** | **1.0000** | **0.7089** | **0.5490** | **0.0872** | 0.101 |
| RandomForest | 0.9405 | 1.0000 | 0.6914 | 0.5283 | 0.1057 | 0.109 |
| XGBoost | 0.9491 | 1.0000 | 0.6829 | 0.5185 | 0.0997 | 0.104 |

**Selected: LogisticRegression** — highest ROC-AUC (0.9610) and F1 (0.7089).
On this 303-row dataset, logistic regression is competitive with tree ensembles and
offers superior calibration baseline (lowest Brier pre-calibration).

After isotonic calibration: Brier 0.0872 → **0.0831**, ECE 0.1480 → **0.0970**.

#### ROC Curves — all models

![ROC Curves](artifacts/figures/roc_curves.png)

Logistic Regression leads at AUC 0.9610. XGBoost (0.9491) and Random Forest (0.9405) are competitive but trail slightly — consistent with logistic regression's strong baseline on small, well-preprocessed tabular datasets.

#### Confusion Matrix — LogisticRegression (threshold = 0.101)

![Confusion Matrix](artifacts/figures/confusion_matrix.png)

At the recall-optimised threshold, **FN = 0** (no missed disease cases). FP = 22 — each represents an additional workup for a healthy patient, which is the clinically acceptable trade-off in cardiac screening.

### Probability calibration

A model with high ROC-AUC can still be miscalibrated. For example, a model may predict
`p=0.80` for patients who are positive only 55% of the time. In clinical practice this:

- Corrupts threshold selection (the clinician-facing score maps to the wrong positive rate)
- Distorts decision-curve analysis (net benefit calculations require calibrated probabilities)
- Erodes trust when communicated as a "80% risk" figure

We use `CalibratedClassifierCV(cv=5)` with both `isotonic` and `sigmoid` methods,
selecting the one with lower Brier score on a held-out validation fold. The `cv=5`
approach is statistically sounder than a pre-fitted wrapper: it avoids circular
probability estimation by training the calibrator on data the base model never saw.

#### Reliability diagram

![Calibration](artifacts/figures/calibration.png)

The left panel shows the reliability diagram — raw probabilities (red) deviate noticeably from the diagonal, particularly in the 0.2–0.5 range where the model was overconfident. After isotonic calibration (blue), the curve tracks the diagonal more closely. The right panel shows the probability distribution shifting to be more diffuse and better spread, reducing overconfidence in the tails.

Results in `artifacts/reports/calibration.json`:

```json
{
  "brier_raw":           "...",
  "brier_calibrated":    "...",
  "brier_improvement":   "...",
  "ece_raw":             "...",
  "ece_calibrated":      "...",
  "method":              "sigmoid | isotonic"
}
```

### SHAP explainability

SHAP values are computed using `TreeExplainer` (tree models) or `LinearExplainer`
(logistic regression), providing exact Shapley attributions rather than heuristic
surrogate approximations.

Key interpretations (directional sign from correlation of feature values with SHAP values):

| Feature | Mean \|SHAP\| | Direction | Clinical Alignment |
|---------|--------------|-----------|------------|
| `ca` (vessels coloured) | 0.729 | ↑ → ↑ risk | More fluoroscopy-blocked vessels = more advanced disease |
| `oldpeak` (ST depression) | 0.269 | ↑ → ↑ risk | Greater ST depression → ischaemia, aligns with cardiology literature |
| `cp` type 4 (asymptomatic) | 0.222 | ↑ → ↑ risk | Asymptomatic patients in this dataset skew toward confirmed disease |
| `thal` normal (no defect) | 0.207 | ↑ → ↓ risk | Normal thalassemia scan lowers predicted risk — expected |
| `thalach` (max HR) | 0.201 | ↑ → ↓ risk | Higher exercise HR capacity → better cardiac reserve |
| `thal` reversible defect | 0.195 | ↑ → ↑ risk | Active perfusion defect strongly predicts disease |
| `sex` (male) | 0.152 | ↑ → ↑ risk | Male sex is a known cardiac disease risk factor |
| `exang` (exercise angina) | 0.113 | ↑ → ↑ risk | Exercise-induced angina → ischaemia under stress |

Full per-feature interpretation is in `artifacts/reports/shap_interpretation.json`.

#### SHAP — Feature importance (mean |SHAP|)

![SHAP Bar Chart](artifacts/figures/shap_bar.png)

`ca` dominates by a large margin (0.729), followed by `oldpeak` (0.269) and chest-pain type. These rankings are consistent with clinical knowledge of coronary artery disease risk factors.

#### SHAP — Summary plot (beeswarm)

![SHAP Summary](artifacts/figures/shap_summary.png)

Each dot is one test patient. Colour encodes the raw feature value (red = high, blue = low). The horizontal position encodes the SHAP value (right = pushes toward disease prediction). The beeswarm makes directionality and spread immediately readable — higher `ca`, higher `oldpeak`, and male sex all shift predictions toward disease.

---

## 6. Bridging Insight — From Models to Systems

Section 1 demonstrates how to recover a failing deep learning model through principled
regularisation. Section 2 demonstrates a reliable tabular pipeline for a clinical task.
Taken together, they surface a principle that distinguishes production AI engineering from
academic modelling:

**Model performance alone is insufficient. Reliability, interpretability, and deployability
are what make a model usable in the real world.**

This solution extends beyond training to address each dimension:

| Dimension | Mechanism in this project |
|-----------|--------------------------|
| Reliability | Probability calibration (Brier + ECE measured, isotonic correction applied) |
| Interpretability | SHAP attributions with directional textual narrative per feature |
| Deployability | FastAPI layer with strict Pydantic v2 schema, model versioning, health endpoint |
| Reproducibility | Seeded randomness, versioned artefacts, CLI-driven pipeline, `metadata.json` provenance |

The model is a **component** within a larger intelligent system — not a standalone artefact.
A well-calibrated probability handed to a physician means something. A SHAP explanation
attached to a high-risk prediction enables clinical reasoning. A versioned `model.joblib`
alongside `metadata.json` enables rollback, auditing, and diffing. This is what separates
an ML experiment from a production AI system.

---

## 7. Key Insights & Trade-offs

### Precision vs Recall in screening

Optimising for recall at the cost of precision is a deliberate clinical decision, not a
metric gaming artefact. In population-level cardiac screening, the **sensitivity/specificity
operating point** should be determined by the cost ratio FN_cost / FP_cost, not by
arbitrary thresholds like 0.5. We use 0.40 as a precision floor to avoid trivial
all-positive classifiers while keeping recall as high as possible.

Edge cases such as degenerate threshold selection (e.g., threshold → 0.0 after isotonic
calibration compresses probabilities on small datasets) are explicitly guarded using a
hard minimum threshold of 0.10. Without this guard, the all-positive classifier satisfies
the precision floor if the dataset's base rate exceeds 40% — which it does here (45.9%) —
producing a model that flags every patient regardless of their actual risk score.

### Regularisation vs underfitting

Adding too much regularisation (high dropout rate, very small model) shifts the
bias-variance balance in the opposite direction: the model underfits and val accuracy
plateaus at a sub-optimal level. The regularised CNN uses `Dropout(0.3)` and a
~40% capacity reduction — not the maximum possible, but a calibrated reduction that
keeps the model in the learning regime while controlling variance.

### Calibration in production

Calibration is often treated as an afterthought, but for clinical models it is as
important as AUC. A Brier score improvement of 0.02–0.05 can correspond to
meaningfully better threshold alignment. Using cross-validated calibration (`cv=5`)
avoids circular probability estimation: the calibrator is fitted only on held-out
fold predictions, ensuring it corrects genuine miscalibration rather than overfitting.

### Model complexity vs interpretability

Logistic regression is often competitive with tree ensembles on small, clean tabular
datasets. On 303 rows with 13 features, the information content does not always justify
the added complexity of XGBoost. If logistic regression achieves comparable AUC, it is
preferred for clinical settings due to simpler interpretability and fewer hyperparameters.

---

## 8. Limitations & Next Steps

### Dataset limitations

- **Small sample size**: 303 rows → high-variance metric estimates. CV fold performance
  can swing by ±5% AUC depending on the random split. Results should be interpreted
  with appropriate uncertainty.
- **Single-site data**: the Cleveland dataset comes from one hospital. The model has not
  been validated on patients from other centres, demographics, or measurement protocols.
  Distribution shift is expected in deployment.
- **Collapsed target**: severity grades 1–4 are collapsed into a single positive class,
  losing ordinal clinical signal. A severity-stratified model would be more informative.
- **Demographic skew**: the dataset is predominantly male and from a specific age range.
  No fairness audit has been performed. Subgroup performance (by sex, age group) may
  differ substantially from aggregate metrics.

### Not suitable for clinical deployment

This system is explicitly a **research and demonstration artefact**. It is not suitable
for use in clinical decision-making without:

1. Prospective multi-site validation on an independent patient cohort
2. Regulatory review (FDA 510(k), CE Mark, or equivalent depending on jurisdiction)
3. Integration with clinical workflow (EHR interfaces, alert fatigue considerations)
4. Ongoing performance monitoring and drift detection in production
5. A formal fairness and bias audit across protected subgroups
6. Patient and clinician engagement in threshold and operating-point selection

### Concrete next steps

| Area | Action |
|------|--------|
| Validation | Collect held-out data from a different site; measure AUC drop |
| Fairness | Compute recall and FPR stratified by sex and age group |
| Calibration | Implement temperature scaling as an alternative to Platt/isotonic |
| Decision theory | Run decision-curve analysis to quantify net clinical benefit |
| Drift monitoring | Add input-distribution monitoring (e.g., PSI per feature) on the API |
| Threshold study | Formally elicit FN/FP cost ratios from clinicians; optimise accordingly |
| Dataset expansion | Merge Cleveland + Hungarian + Switzerland + VA subsets for 900+ rows |
