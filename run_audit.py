#!/usr/bin/env python3
"""CLI entry point: python run_audit.py data/sample_dirty.csv --label label"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.pipeline import AuditConfig, run_audit  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Data Quality Sentinel audit.")
    parser.add_argument("csv_path", type=Path, help="Path to input CSV")
    parser.add_argument("--label", type=str, default=None, help="Label column name")
    parser.add_argument("--output", type=Path, default=Path("output"), help="Output directory")
    parser.add_argument("--epochs", type=int, default=40, help="Autoencoder training epochs")
    args = parser.parse_args()

    import pandas as pd

    df = pd.read_csv(args.csv_path)
    config = AuditConfig(label_col=args.label, ae_epochs=args.epochs, force_cpu=True)
    result = run_audit(df, config=config, output_dir=args.output)

    print(result.readiness.summary if result.readiness else "Done.")
    print(f"Exports written to: {args.output.resolve()}")
    for name, path in result.export_paths.items():
        print(f"  {name}: {path}")


if __name__ == "__main__":
    main()
