"""ML readiness score from audit issues and anomaly results."""

from __future__ import annotations

from dataclasses import dataclass

from src.audit.issues import AuditIssue, IssueSeverity


@dataclass
class ReadinessResult:
    score: float
    grade: str
    deductions: list[dict]
    summary: str


SEVERITY_PENALTY = {
    IssueSeverity.INFO: 1.0,
    IssueSeverity.WARNING: 4.0,
    IssueSeverity.CRITICAL: 10.0,
}

CHECK_EXTRA_PENALTY = {
    "duplicate_rows": 3.0,
    "target_leakage_correlation": 5.0,
    "single_class_label": 15.0,
}


def _grade(score: float) -> str:
    if score >= 90:
        return "A"
    if score >= 75:
        return "B"
    if score >= 60:
        return "C"
    if score >= 45:
        return "D"
    return "F"


def compute_readiness_score(
    issues: list[AuditIssue],
    anomaly_row_pct: float = 0.0,
    anomaly_penalty_scale: float = 0.15,
) -> ReadinessResult:
    """
    Start at 100 and subtract penalties per issue.
    anomaly_row_pct: fraction of rows flagged as high reconstruction error (0–100 scale input as percent).
    """
    score = 100.0
    deductions: list[dict] = []

    for issue in issues:
        base = SEVERITY_PENALTY.get(issue.severity, 2.0)
        extra = CHECK_EXTRA_PENALTY.get(issue.check_id, 0.0)
        amount = base + extra
        score -= amount
        deductions.append(
            {
                "check_id": issue.check_id,
                "severity": issue.severity.value,
                "column": issue.column,
                "penalty": amount,
                "message": issue.message,
            }
        )

    if anomaly_row_pct > 0:
        anomaly_penalty = min(25.0, anomaly_row_pct * anomaly_penalty_scale)
        score -= anomaly_penalty
        deductions.append(
            {
                "check_id": "pytorch_anomaly",
                "severity": "warning" if anomaly_row_pct < 15 else "critical",
                "column": None,
                "penalty": anomaly_penalty,
                "message": f"{anomaly_row_pct:.1f}% of rows have high reconstruction error (PyTorch autoencoder).",
            }
        )

    score = max(0.0, min(100.0, score))
    grade = _grade(score)
    critical_n = sum(1 for i in issues if i.severity == IssueSeverity.CRITICAL)
    warning_n = sum(1 for i in issues if i.severity == IssueSeverity.WARNING)
    summary = (
        f"ML readiness {score:.0f}/100 (grade {grade}). "
        f"{critical_n} critical, {warning_n} warning rule findings"
        + (f"; {anomaly_row_pct:.1f}% anomalous rows." if anomaly_row_pct > 0 else ".")
    )
    return ReadinessResult(score=score, grade=grade, deductions=deductions, summary=summary)
