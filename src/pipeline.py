"""End-to-end audit pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from src.audit.issues import AuditIssue, IssueSeverity, run_rule_audit
from src.audit.readiness import ReadinessResult, compute_readiness_score
from src.export import apply_cleaning, build_markdown_report, write_exports
from src.model.anomaly import AnomalyResult, detect_anomalies
from src.preprocess import FeatureMatrix, build_feature_matrix


@dataclass
class AuditConfig:
    label_col: str | None = None
    correlation_threshold: float = 0.95
    anomaly_quantile: float = 0.95
    ae_epochs: int = 40
    force_cpu: bool = True
    drop_duplicates_on_clean: bool = True
    auto_drop_id_like: bool = False
    auto_drop_leakage: bool = False


@dataclass
class AuditResult:
    df: pd.DataFrame
    issues: list[AuditIssue] = field(default_factory=list)
    readiness: ReadinessResult | None = None
    anomaly: AnomalyResult | None = None
    feature_matrix: FeatureMatrix | None = None
    df_cleaned: pd.DataFrame | None = None
    report_markdown: str = ""
    export_paths: dict[str, Path] = field(default_factory=dict)


def _columns_to_drop(issues: list[AuditIssue], config: AuditConfig) -> tuple[list[str], list[str]]:
    id_like: list[str] = []
    leakage: list[str] = []
    for issue in issues:
        if issue.column is None:
            continue
        if config.auto_drop_id_like and issue.check_id == "id_like_column":
            if issue.severity in (IssueSeverity.WARNING, IssueSeverity.CRITICAL):
                id_like.append(issue.column)
        if config.auto_drop_leakage and issue.check_id == "target_leakage_correlation":
            leakage.append(issue.column)
    return id_like, leakage


def run_audit(
    df: pd.DataFrame,
    config: AuditConfig | None = None,
    output_dir: Path | None = None,
) -> AuditResult:
    config = config or AuditConfig()
    issues = run_rule_audit(
        df,
        label_col=config.label_col,
        correlation_threshold=config.correlation_threshold,
    )

    exclude = [config.label_col] if config.label_col else []
    fm = build_feature_matrix(df, exclude_columns=exclude)
    anomaly: AnomalyResult | None = None
    if fm is not None:
        anomaly = detect_anomalies(
            fm.X,
            epochs=config.ae_epochs,
            anomaly_quantile=config.anomaly_quantile,
            force_cpu=config.force_cpu,
        )

    anomaly_pct = anomaly.anomalous_row_pct if anomaly and not anomaly.skipped else 0.0
    readiness = compute_readiness_score(issues, anomaly_row_pct=anomaly_pct)

    id_drop, leak_drop = _columns_to_drop(issues, config)
    df_cleaned = apply_cleaning(
        df,
        drop_duplicates=config.drop_duplicates_on_clean,
        drop_id_like=id_drop if config.auto_drop_id_like else [],
        drop_leakage_columns=leak_drop if config.auto_drop_leakage else [],
    )

    cleaning_applied = {
        "drop_duplicates": config.drop_duplicates_on_clean,
        "auto_drop_id_like": config.auto_drop_id_like,
        "auto_drop_leakage": config.auto_drop_leakage,
        "columns_dropped": list(set(id_drop + leak_drop)),
    }

    report = build_markdown_report(
        issues=issues,
        readiness=readiness,
        anomaly=anomaly,
        row_count=len(df),
        column_count=len(df.columns),
        label_col=config.label_col,
        cleaning_applied=cleaning_applied,
    )

    result = AuditResult(
        df=df,
        issues=issues,
        readiness=readiness,
        anomaly=anomaly,
        feature_matrix=fm,
        df_cleaned=df_cleaned,
        report_markdown=report,
    )

    if output_dir is not None:
        result.export_paths = write_exports(
            output_dir,
            df_original=df,
            df_cleaned=df_cleaned,
            issues=issues,
            readiness=readiness,
            report_md=report,
            anomaly=anomaly,
        )

    return result


def load_csv(path: str | Path) -> pd.DataFrame:
    return pd.read_csv(path)
