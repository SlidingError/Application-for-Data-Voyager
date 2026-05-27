# Data Quality Sentinel

Audit tabular CSV datasets for **ML readiness** before modeling. Combines fast **rule-based checks** (missing values, duplicates, leakage hints, imbalance) with a **CPU-trained PyTorch autoencoder** that flags multivariate row anomalies via reconstruction error.

Built for assignments where **process, reasoning, and ownership** matter more than UI polish or full codebase completeness.

## Features

- Upload a CSV (or use the included sample).
- Rule-based findings with severity (`info` / `warning` / `critical`).
- Small fully-connected autoencoder trained on CPU — no GPU required.
- **ML readiness score** (0–100) with letter grade.
- Export: Markdown report, issues CSV, cleaned CSV, anomaly scores.

## Quick start

### 1. Install dependencies

```bash
cd "Application for Data Voyager"
python -m venv .venv
.venv\Scripts\activate   # Windows
pip install -r requirements.txt
```

### 2. Run from the command line

```bash
python run_audit.py data/sample_dirty.csv --label label --output output
```

Check `output/audit_report.md` and `output/audit_issues.csv`.

### 3. Run the web UI

```bash
streamlit run app.py
```

Then upload a CSV or click **Load sample dataset** → **Run audit**.

## Project layout

```text
├── app.py                 # Streamlit UI
├── run_audit.py           # CLI entry point
├── requirements.txt
├── DECISIONS.md           # Design rationale (read this for grading context)
├── data/
│   └── sample_dirty.csv   # Demo dataset with intentional issues
├── src/
│   ├── audit/             # Rule checks + readiness score
│   ├── model/             # PyTorch autoencoder + training
│   ├── preprocess.py      # Feature matrix for AE
│   ├── pipeline.py        # End-to-end orchestration
│   └── export.py          # Reports and cleaned CSV
└── output/                # Created by CLI (gitignored)
```

## Configuration (UI sidebar or code)

| Option | Default | Purpose |
|--------|---------|---------|
| Label column | none | Enables imbalance + correlation leakage checks |
| Leakage correlation threshold | 0.95 | Flag numeric features highly correlated with label |
| Autoencoder epochs | 40 | CPU training length |
| Anomaly quantile | 0.95 | Rows above this reconstruction MSE quantile are flagged |
| Drop duplicates | on | Cleaning step |
| Auto-drop ID / leakage columns | off | Opt-in destructive cleaning |

Programmatic example:

```python
from src.pipeline import AuditConfig, run_audit
import pandas as pd

df = pd.read_csv("data/sample_dirty.csv")
config = AuditConfig(label_col="label", ae_epochs=40, force_cpu=True)
result = run_audit(df, config=config, output_dir="output")
print(result.readiness.summary)
```

## How readiness is scored

Starts at **100** and subtracts penalties per finding (by severity) plus a small term for the fraction of autoencoder-flagged rows. See [DECISIONS.md](DECISIONS.md) for weights and limitations.

## Requirements

- Python 3.10+
- PyTorch (CPU build is fine)
- pandas, scikit-learn, streamlit

## Sample dataset issues

`data/sample_dirty.csv` includes:

- Missing values, outliers, ID-like `user_id`
- Suspicious column names (`future_revenue`, `target_score`)
- Optional label column `label` for leakage/imbalance checks

## Power-friendly usage

- Training defaults to **CPU** (`force_cpu=True`).
- Use fewer epochs (10–20) while iterating unplugged.
- Run full audits while plugged in; use exports for writing/analysis offline.

## License

Use freely for coursework and learning.
