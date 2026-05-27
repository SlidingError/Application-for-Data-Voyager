"""Streamlit UI for Data Quality Sentinel."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.export import issues_to_dataframe  # noqa: E402
from src.pipeline import AuditConfig, run_audit  # noqa: E402

st.set_page_config(
    page_title="Data Quality Sentinel",
    page_icon="🛡️",
    layout="wide",
)

st.title("Data Quality Sentinel")
st.caption(
    "Audit tabular CSVs for ML readiness — rule-based checks plus a CPU-trained PyTorch autoencoder."
)

with st.sidebar:
    st.header("Settings")
    correlation_threshold = st.slider(
        "Leakage correlation threshold",
        0.8,
        0.99,
        0.95,
        0.01,
    )
    ae_epochs = st.slider("Autoencoder epochs (CPU)", 10, 100, 40, 5)
    anomaly_quantile = st.slider("Anomaly quantile", 0.9, 0.99, 0.95, 0.01)
    drop_duplicates = st.checkbox("Drop duplicate rows when cleaning", True)
    auto_drop_id = st.checkbox("Auto-drop ID-like columns when cleaning", False)
    auto_drop_leak = st.checkbox("Auto-drop high-correlation leakage columns", False)

uploaded = st.file_uploader("Upload CSV", type=["csv"])
sample_path = ROOT / "data" / "sample_dirty.csv"
use_sample = st.button("Load sample dataset")

df: pd.DataFrame | None = None
if use_sample and sample_path.exists():
    df = pd.read_csv(sample_path)
elif uploaded is not None:
    df = pd.read_csv(uploaded)

if df is not None:
    with st.sidebar:
        label_col = st.selectbox(
            "Label column (optional)",
            ["(none)"] + list(df.columns),
            help="Used for class imbalance and target-leakage checks.",
        )

    st.subheader("Dataset preview")
    st.dataframe(df.head(20), use_container_width=True)
    st.write(f"**Shape:** {df.shape[0]} rows × {df.shape[1]} columns")

    if st.button("Run audit", type="primary"):
        with st.spinner("Running rule checks and training autoencoder on CPU…"):
            config = AuditConfig(
                label_col=None if label_col == "(none)" else label_col,
                correlation_threshold=correlation_threshold,
                ae_epochs=ae_epochs,
                anomaly_quantile=anomaly_quantile,
                force_cpu=True,
                drop_duplicates_on_clean=drop_duplicates,
                auto_drop_id_like=auto_drop_id,
                auto_drop_leakage=auto_drop_leak,
            )
            st.session_state["audit_result"] = run_audit(df, config=config)

if "audit_result" in st.session_state:
    result = st.session_state["audit_result"]
    readiness = result.readiness

    st.divider()
    col1, col2, col3 = st.columns(3)
    if readiness:
        col1.metric("ML readiness", f"{readiness.score:.0f}/100")
        col2.metric("Grade", readiness.grade)
    col3.metric("Issues found", len(result.issues))

    if readiness:
        st.info(readiness.summary)

    st.subheader("Rule-based issues")
    if result.issues:
        st.dataframe(issues_to_dataframe(result.issues), use_container_width=True)
    else:
        st.success("No rule-based issues detected.")

    st.subheader("PyTorch anomaly detection")
    if result.anomaly and not result.anomaly.skipped:
        a = result.anomaly
        c1, c2, c3 = st.columns(3)
        c1.metric("Anomalous rows", f"{int(a.anomalous_mask.sum())}")
        c2.metric("Anomalous %", f"{a.anomalous_row_pct:.1f}%")
        c3.metric("Train MSE (final)", f"{a.train_loss_final:.4f}")
        st.caption(
            f"Reconstruction MSE threshold: {a.threshold:.6f} · Epochs: {a.epochs_trained}"
        )
        err_df = pd.DataFrame(
            {
                "reconstruction_error": a.reconstruction_errors,
                "is_anomalous": a.anomalous_mask,
            }
        )
        st.dataframe(
            err_df.sort_values("reconstruction_error", ascending=False).head(15),
            use_container_width=True,
        )
    else:
        reason = (
            result.anomaly.skip_reason
            if result.anomaly
            else "Feature matrix could not be built."
        )
        st.warning(f"Autoencoder skipped: {reason}")

    st.subheader("Cleaned dataset preview")
    if result.df_cleaned is not None:
        st.dataframe(result.df_cleaned.head(20), use_container_width=True)

    st.subheader("Export")
    st.download_button(
        "Download audit report (Markdown)",
        result.report_markdown,
        file_name="audit_report.md",
        mime="text/markdown",
    )
    if result.df_cleaned is not None:
        st.download_button(
            "Download cleaned CSV",
            result.df_cleaned.to_csv(index=False),
            file_name="cleaned_dataset.csv",
            mime="text/csv",
        )
    st.download_button(
        "Download issues CSV",
        issues_to_dataframe(result.issues).to_csv(index=False),
        file_name="audit_issues.csv",
        mime="text/csv",
    )

    with st.expander("Full markdown report"):
        st.markdown(result.report_markdown)
else:
    st.markdown(
        """
        **Get started:** upload a CSV or load the sample dataset, then click **Run audit**.

        The sample includes duplicate rows, missing values, an ID column, outliers,
        suspicious names (`future_revenue`), and a label correlated with `target_score`.
        """
    )
