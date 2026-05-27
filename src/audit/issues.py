"""Rule-based data quality checks."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any

import numpy as np
import pandas as pd


class IssueSeverity(str, Enum):
    INFO = "info"
    WARNING = "warning"
    CRITICAL = "critical"


@dataclass
class AuditIssue:
    check_id: str
    severity: IssueSeverity
    column: str | None
    message: str
    details: dict[str, Any] | None = None


def _add(issues: list[AuditIssue], issue: AuditIssue) -> None:
    issues.append(issue)


def check_duplicates(df: pd.DataFrame) -> list[AuditIssue]:
    issues: list[AuditIssue] = []
    n_dup = int(df.duplicated().sum())
    if n_dup > 0:
        pct = 100.0 * n_dup / len(df)
        sev = IssueSeverity.CRITICAL if pct > 5 else IssueSeverity.WARNING
        _add(
            issues,
            AuditIssue(
                "duplicate_rows",
                sev,
                None,
                f"Found {n_dup} duplicate rows ({pct:.1f}% of dataset).",
                {"count": n_dup, "pct": pct},
            ),
        )
    return issues


def check_missing(df: pd.DataFrame, missing_warn_pct: float = 5.0) -> list[AuditIssue]:
    issues: list[AuditIssue] = []
    for col in df.columns:
        pct = 100.0 * df[col].isna().mean()
        if pct == 0:
            continue
        sev = (
            IssueSeverity.CRITICAL
            if pct > 30
            else IssueSeverity.WARNING
            if pct > missing_warn_pct
            else IssueSeverity.INFO
        )
        _add(
            issues,
            AuditIssue(
                "missing_values",
                sev,
                col,
                f"Column '{col}' has {pct:.1f}% missing values.",
                {"pct_missing": pct},
            ),
        )
    return issues


def check_constant_and_cardinality(df: pd.DataFrame) -> list[AuditIssue]:
    issues: list[AuditIssue] = []
    n = len(df)
    if n == 0:
        return issues

    for col in df.columns:
        nunique = df[col].nunique(dropna=True)
        if nunique <= 1:
            _add(
                issues,
                AuditIssue(
                    "constant_column",
                    IssueSeverity.WARNING,
                    col,
                    f"Column '{col}' is constant or has a single unique value.",
                    {"nunique": int(nunique)},
                ),
            )
            continue

        ratio = nunique / n
        if ratio > 0.95 and n > 20:
            _add(
                issues,
                AuditIssue(
                    "near_unique_column",
                    IssueSeverity.WARNING,
                    col,
                    f"Column '{col}' has {nunique} unique values ({ratio * 100:.1f}% of rows) — possible ID or leak.",
                    {"nunique": int(nunique), "unique_ratio": ratio},
                ),
            )
        elif df[col].dtype == "object" or str(df[col].dtype) == "category":
            if ratio > 0.5 and nunique > 100:
                _add(
                    issues,
                    AuditIssue(
                        "high_cardinality_categorical",
                        IssueSeverity.INFO,
                        col,
                        f"High-cardinality categorical '{col}' ({nunique} levels) may need encoding strategy.",
                        {"nunique": int(nunique)},
                    ),
                )
    return issues


def check_id_like(df: pd.DataFrame) -> list[AuditIssue]:
    issues: list[AuditIssue] = []
    n = len(df)
    for col in df.columns:
        if df[col].nunique(dropna=False) == n and n > 1:
            name_lower = col.lower()
            id_hints = ("id", "uuid", "key", "index", "guid")
            hinted = any(h in name_lower for h in id_hints)
            _add(
                issues,
                AuditIssue(
                    "id_like_column",
                    IssueSeverity.WARNING if hinted else IssueSeverity.INFO,
                    col,
                    f"Column '{col}' is unique on every row — likely an identifier, not a feature.",
                    {"unique_per_row": True},
                ),
            )
    return issues


def check_outliers_iqr(df: pd.DataFrame, iqr_multiplier: float = 1.5) -> list[AuditIssue]:
    issues: list[AuditIssue] = []
    numeric = df.select_dtypes(include=[np.number]).columns
    for col in numeric:
        series = df[col].dropna()
        if len(series) < 4:
            continue
        q1, q3 = series.quantile(0.25), series.quantile(0.75)
        iqr = q3 - q1
        if iqr == 0:
            continue
        low = q1 - iqr_multiplier * iqr
        high = q3 + iqr_multiplier * iqr
        outlier_mask = (df[col] < low) | (df[col] > high)
        n_out = int(outlier_mask.sum())
        if n_out == 0:
            continue
        pct = 100.0 * n_out / len(df)
        sev = IssueSeverity.WARNING if pct > 10 else IssueSeverity.INFO
        _add(
            issues,
            AuditIssue(
                "outliers_iqr",
                sev,
                col,
                f"Column '{col}' has {n_out} IQR outliers ({pct:.1f}% of rows).",
                {"count": n_out, "pct": pct, "low": float(low), "high": float(high)},
            ),
        )
    return issues


def check_label_imbalance(df: pd.DataFrame, label_col: str) -> list[AuditIssue]:
    issues: list[AuditIssue] = []
    if label_col not in df.columns:
        return issues
    counts = df[label_col].value_counts(dropna=False)
    if len(counts) < 2:
        _add(
            issues,
            AuditIssue(
                "single_class_label",
                IssueSeverity.CRITICAL,
                label_col,
                f"Label column '{label_col}' has fewer than 2 classes.",
                {"class_counts": counts.to_dict()},
            ),
        )
        return issues
    majority = counts.max()
    minority = counts.min()
    ratio = majority / minority if minority > 0 else float("inf")
    if ratio >= 10:
        sev = IssueSeverity.CRITICAL if ratio >= 50 else IssueSeverity.WARNING
        _add(
            issues,
            AuditIssue(
                "class_imbalance",
                sev,
                label_col,
                f"Label '{label_col}' is imbalanced (majority/minority ratio ≈ {ratio:.1f}:1).",
                {"ratio": ratio, "class_counts": {str(k): int(v) for k, v in counts.items()}},
            ),
        )
    return issues


def check_target_leakage(
    df: pd.DataFrame, label_col: str, correlation_threshold: float = 0.95
) -> list[AuditIssue]:
    issues: list[AuditIssue] = []
    if label_col not in df.columns:
        return issues

    y = df[label_col]
    if not pd.api.types.is_numeric_dtype(y):
        y_enc = pd.Categorical(y).codes
        if len(np.unique(y_enc)) < 2:
            return issues
        y_series = pd.Series(y_enc, index=df.index)
    else:
        y_series = y.astype(float)

    numeric_cols = df.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        if col == label_col:
            continue
        pair = pd.concat([df[col], y_series], axis=1).dropna()
        if len(pair) < 10:
            continue
        corr = abs(pair.iloc[:, 0].corr(pair.iloc[:, 1]))
        if corr is not None and not np.isnan(corr) and corr >= correlation_threshold:
            _add(
                issues,
                AuditIssue(
                    "target_leakage_correlation",
                    IssueSeverity.CRITICAL,
                    col,
                    f"Column '{col}' has |correlation| ≈ {corr:.3f} with label — possible target leakage.",
                    {"correlation": float(corr), "label": label_col},
                ),
            )

    leak_names = (
        "target",
        "label",
        "outcome",
        "y_true",
        "prediction",
        "score",
        "future",
        "next_",
        "post_",
    )
    for col in df.columns:
        if col == label_col:
            continue
        lower = col.lower()
        for hint in leak_names:
            if hint in lower:
                _add(
                    issues,
                    AuditIssue(
                        "suspicious_column_name",
                        IssueSeverity.WARNING,
                        col,
                        f"Column name '{col}' suggests post-outcome or target information.",
                        {"matched_hint": hint},
                    ),
                )
                break
    return issues


def check_datetime_leakage(df: pd.DataFrame, label_col: str | None = None) -> list[AuditIssue]:
    """Flag columns whose names suggest future information on date-like fields."""
    issues: list[AuditIssue] = []
    date_name_hints = ("date", "time", "timestamp", "created", "updated", "signup", "expir")
    for col in df.columns:
        if col == label_col:
            continue
        lower = col.lower()
        name_suggests_date = any(h in lower for h in date_name_hints)
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            is_date_like = True
        elif pd.api.types.is_numeric_dtype(df[col]) and not name_suggests_date:
            continue
        elif df[col].dtype == "object" or name_suggests_date:
            try:
                parsed = pd.to_datetime(df[col], errors="coerce")
            except Exception:
                continue
            if parsed.notna().mean() < 0.8:
                continue
            is_date_like = True
        else:
            continue
        if not is_date_like:
            continue
        if "future" in lower or "next" in lower:
            _add(
                issues,
                AuditIssue(
                    "future_date_column_name",
                    IssueSeverity.WARNING,
                    col,
                    f"Datetime column '{col}' name suggests future information.",
                    {},
                ),
            )
    return issues


def run_rule_audit(
    df: pd.DataFrame,
    label_col: str | None = None,
    correlation_threshold: float = 0.95,
) -> list[AuditIssue]:
    """Run all rule-based checks and return a flat list of issues."""
    issues: list[AuditIssue] = []
    issues.extend(check_duplicates(df))
    issues.extend(check_missing(df))
    issues.extend(check_constant_and_cardinality(df))
    issues.extend(check_id_like(df))
    issues.extend(check_outliers_iqr(df))
    issues.extend(check_datetime_leakage(df, label_col))
    if label_col:
        issues.extend(check_label_imbalance(df, label_col))
        issues.extend(check_target_leakage(df, label_col, correlation_threshold))
    return issues
