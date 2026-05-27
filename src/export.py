"""Export cleaned datasets and markdown audit reports."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from src.audit.issues import AuditIssue
from src.audit.readiness import ReadinessResult
from src.model.anomaly import AnomalyResult


def apply_cleaning(
    df: pd.DataFrame,
    *,
    drop_duplicates: bool = True,
    drop_id_like: list[str] | None = None,
    drop_leakage_columns: list[str] | None = None,
) -> pd.DataFrame:
    out = df.copy()
    if drop_duplicates:
        out = out.drop_duplicates()
    cols_to_drop = set(drop_id_like or []) | set(drop_leakage_columns or [])
    if cols_to_drop:
        out = out.drop(columns=[c for c in cols_to_drop if c in out.columns], errors="ignore")
    return out


def issues_to_dataframe(issues: list[AuditIssue]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "check_id": i.check_id,
                "severity": i.severity.value,
                "column": i.column,
                "message": i.message,
                "details": str(i.details) if i.details else "",
            }
            for i in issues
        ]
    )


def build_markdown_report(
    *,
    issues: list[AuditIssue],
    readiness: ReadinessResult,
    anomaly: AnomalyResult | None,
    row_count: int,
    column_count: int,
    label_col: str | None,
    cleaning_applied: dict,
) -> str:
    lines = [
        "# Data Quality Sentinel — Audit Report",
        "",
        f"Generated: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}",
        "",
        "## Summary",
        "",
        f"- **Rows:** {row_count}",
        f"- **Columns:** {column_count}",
        f"- **Label column:** {label_col or '(not specified)'}",
        f"- **ML readiness:** {readiness.score:.0f}/100 (grade **{readiness.grade}**)",
        "",
        readiness.summary,
        "",
        "## Rule-based findings",
        "",
    ]
    if not issues:
        lines.append("No rule-based issues detected.")
    else:
        lines.append("| Severity | Check | Column | Message |")
        lines.append("|----------|-------|--------|---------|")
        for i in issues:
            lines.append(
                f"| {i.severity.value} | {i.check_id} | {i.column or '—'} | {i.message} |"
            )

    lines.extend(["", "## PyTorch autoencoder (anomaly detection)", ""])
    if anomaly is None or anomaly.skipped:
        reason = anomaly.skip_reason if anomaly else "Not run."
        lines.append(f"Skipped: {reason}")
    else:
        lines.extend(
            [
                f"- Epochs trained: {anomaly.epochs_trained}",
                f"- Final train MSE: {anomaly.train_loss_final:.6f}",
                f"- Anomaly threshold (reconstruction MSE, q95): {anomaly.threshold:.6f}",
                f"- Rows flagged: {anomaly.anomalous_mask.sum()} ({anomaly.anomalous_row_pct:.1f}%)",
            ]
        )

    lines.extend(["", "## Cleaning applied", ""])
    for k, v in cleaning_applied.items():
        lines.append(f"- **{k}:** {v}")

    lines.extend(["", "## Readiness deductions", ""])
    if readiness.deductions:
        for d in readiness.deductions:
            lines.append(
                f"- `-{d['penalty']:.1f}` **{d['check_id']}** ({d['severity']}): {d['message']}"
            )
    else:
        lines.append("No deductions.")

    lines.append("")
    return "\n".join(lines)


def write_exports(
    output_dir: Path,
    *,
    df_original: pd.DataFrame,
    df_cleaned: pd.DataFrame,
    issues: list[AuditIssue],
    readiness: ReadinessResult,
    report_md: str,
    anomaly: AnomalyResult | None = None,
) -> dict[str, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "cleaned_csv": output_dir / "cleaned_dataset.csv",
        "issues_csv": output_dir / "audit_issues.csv",
        "report_md": output_dir / "audit_report.md",
        "readiness_csv": output_dir / "readiness_summary.csv",
    }
    df_cleaned.to_csv(paths["cleaned_csv"], index=False)
    issues_to_dataframe(issues).to_csv(paths["issues_csv"], index=False)
    paths["report_md"].write_text(report_md, encoding="utf-8")
    pd.DataFrame(
        [
            {
                "score": readiness.score,
                "grade": readiness.grade,
                "summary": readiness.summary,
            }
        ]
    ).to_csv(paths["readiness_csv"], index=False)
    if anomaly is not None and not anomaly.skipped:
        p = output_dir / "anomaly_scores.csv"
        pd.DataFrame(
            {
                "reconstruction_error": anomaly.reconstruction_errors,
                "is_anomalous": anomaly.anomalous_mask,
            },
            index=df_original.index[: len(anomaly.reconstruction_errors)],
        ).to_csv(p)
        paths["anomaly_csv"] = p
    return paths
