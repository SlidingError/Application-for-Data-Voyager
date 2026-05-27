# Design decisions — Data Quality Sentinel

This document records **why** the application is built the way it is. It is meant for reviewers who care about process, reasoning, and ownership more than UI polish.

---

## Problem framing

**Goal:** Help someone preparing tabular data for ML answer: *“Is this dataset safe to model, and what should I fix first?”*

**Non-goals (by design):**

- Not a full ETL platform or production data catalog.
- Not a polished product UI — Streamlit is a thin shell over an auditable pipeline.
- Not GPU-heavy deep learning — training must remain viable on battery with CPU only.

---

## Architecture: two complementary detectors

### 1. Rule-based audit (`src/audit/issues.py`)

**Why rules first?** They are interpretable, fast, and map directly to common ML failure modes (leakage, IDs, duplicates, imbalance). Each finding has a `check_id`, `severity`, and optional `column` so results export cleanly to CSV/Markdown.

**Checks implemented:**

| Check | Rationale |
|-------|-----------|
| Duplicate rows | Duplicates inflate metrics and break holdout splits. |
| Missing values | Thresholds at 5% (info) / 30% (critical) reflect typical imputation pain. |
| Constant / near-unique columns | Constants carry no signal; near-unique columns are often IDs or leaks. |
| ID-like columns | Unique-per-row features usually should not be fed to models as-is. |
| IQR outliers | Simple, scale-aware heuristic; flagged as info unless >10% of rows. |
| Class imbalance | Ratio ≥10:1 warns; ≥50:1 is critical — common tabular pitfall. |
| Target leakage (correlation) | \|r\| ≥ 0.95 with label is a strong red flag for numeric features. |
| Suspicious column names | Names containing `target`, `future`, `next_`, etc. catch leaks rules miss. |
| Datetime name heuristics | Only on date-like columns (dtype or name hints), not arbitrary integers. |

**What we deliberately did not do:** Automatic causal discovery, SHAP-based leak detection, or LLM-generated explanations — too heavy and hard to defend in a short assignment.

### 2. PyTorch autoencoder (`src/model/`)

**Why an autoencoder?** It learns “typical” row patterns in numeric feature space and flags rows with **high reconstruction MSE**. That catches multivariate weird rows (e.g. age=999 with otherwise normal profile) that univariate IQR rules miss one column at a time.

**Model choice:** Fully connected encoder–decoder with a bottleneck sized from `n_features` (capped for speed). No convolutions — data is tabular, not spatial.

**Training defaults:**

- `force_cpu=True` — avoids GPU drain on USB-C power budgets.
- 40 epochs, batch 64, Adam lr=1e-3 — enough for small CSVs; user can lower in UI/CLI.
- Train on **all rows** (unsupervised) — we do not assume a clean “normal only” set; instead, flag the top quantile (default 95th percentile) of reconstruction error.

**Anomaly definition:** Row is anomalous if MSE > `quantile(errors, q=0.95)`. At least ~5% flagged by construction on typical runs; the **readiness score** scales penalty by that percentage (capped).

**Alternative considered:** Isolation Forest (sklearn). Rejected as primary because the assignment calls for **PyTorch**; we still use sklearn only for preprocessing (impute, scale, one-hot).

---

## ML readiness score (`src/audit/readiness.py`)

**Why a single score?** Gives a headline metric for reports and comparison across datasets.

**Method:** Start at 100, subtract penalties:

- Info = 1, Warning = 4, Critical = 10 (base).
- Extra penalties for duplicates (+3) and confirmed correlation leakage (+5).
- Anomaly penalty = `min(25, anomaly_pct × 0.15)`.

**Grades:** A≥90, B≥75, C≥60, D≥45, F<45.

**Caveat documented honestly:** The score is a **weighted checklist**, not a calibrated probability of model failure. Ownership means explaining limitations, not over-claiming.

---

## Preprocessing (`src/preprocess.py`)

- Numeric: median impute + `StandardScaler`.
- Categorical: one-hot only if cardinality ≤ 20 (keeps matrix small on CPU).
- Label column excluded from autoencoder features when specified.

**Why cap one-hot cardinality?** High-cardinality columns explode feature dimension and slow training; they are already flagged by rule checks.

---

## Cleaning & export (`src/export.py`, `src/pipeline.py`)

**Default cleaning:** Drop duplicate rows only.

**Optional (off by default):** Auto-drop ID-like or high-correlation leakage columns — destructive; user must opt in via UI/CLI so we do not silently remove data.

**Exports:** `cleaned_dataset.csv`, `audit_issues.csv`, `audit_report.md`, `readiness_summary.csv`, optional `anomaly_scores.csv`.

---

## UI (`app.py`)

**Why Streamlit?** Fastest path to upload → audit → download without investing in frontend grades.

**Flow:** Load CSV → optional label column → run audit → metrics + tables + download buttons.

---

## Sample data (`data/sample_dirty.csv`)

Synthetic 20-row dataset encoding known issues:

- Duplicate-like row (same demographics, different outcomes) — not full row duplicate, to show limits of `duplicated()`.
- Missing `income`, outlier `age`, ID column `user_id`.
- Suspicious names: `future_revenue`, `churn_next_month`, `target_score`.
- Binary `label` for imbalance/leakage hooks.

Use it to demo the pipeline without sharing real PII.

---

## Known limitations (intentional)

1. **Correlation leakage** only tested on numeric features vs label (encoded for categoricals). Low-dimensional or nonlinear leaks may slip through.
2. **Autoencoder** needs ≥10 rows and ≥2 features; tiny tables skip PyTorch gracefully.
3. **No train/val split** in v1 — audit is transductive on the uploaded file.
4. **Readiness score** weights are hand-tuned, not learned from labeled “bad datasets.”

---

## If extending this project

High-value next steps (each documentable as an experiment):

- Compare autoencoder flags vs Isolation Forest on the same matrix.
- Add optional **train-only** threshold fit (user provides `is_train` column).
- Persist `config.yaml` + `model.pt` for reproducible re-runs.
- Per-column reconstruction contribution (per-feature MSE breakdown).

---

## Reproducibility

- `random_seed=42` in `detect_anomalies` for weight init.
- CLI: `python run_audit.py data/sample_dirty.csv --label label --output output`
- UI: `streamlit run app.py`
