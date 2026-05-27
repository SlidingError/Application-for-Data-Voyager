"""Numeric feature matrix for PyTorch autoencoder."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


@dataclass
class FeatureMatrix:
    X: np.ndarray
    feature_names: list[str]
    row_index: pd.Index
    numeric_columns: list[str]
    categorical_columns: list[str]


def build_feature_matrix(
    df: pd.DataFrame,
    exclude_columns: list[str] | None = None,
    max_onehot_cardinality: int = 20,
) -> FeatureMatrix | None:
    """
    Build a standardized numeric matrix from numeric + low-cardinality categorical columns.
    Returns None if fewer than 2 features remain.
    """
    exclude = set(exclude_columns or [])
    work = df.drop(columns=[c for c in exclude if c in df.columns], errors="ignore")

    numeric_cols = work.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = []
    for col in work.select_dtypes(include=["object", "category", "bool"]).columns:
        nunique = work[col].nunique(dropna=True)
        if 1 < nunique <= max_onehot_cardinality:
            cat_cols.append(col)

    if not numeric_cols and not cat_cols:
        return None

    transformers = []
    if numeric_cols:
        transformers.append(
            (
                "num",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric_cols,
            )
        )
    if cat_cols:
        transformers.append(
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        (
                            "onehot",
                            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                        ),
                    ]
                ),
                cat_cols,
            )
        )

    ct = ColumnTransformer(transformers, remainder="drop")
    transformed = ct.fit_transform(work)
    if transformed is None:
        return None

    X = np.asarray(transformed, dtype=np.float32)
    if X.ndim != 2 or X.shape[1] < 2:
        return None

    names: list[str] = []
    for name, trans, cols in ct.transformers_:
        if name == "remainder":
            continue
        if name == "num":
            names.extend(cols)
        elif name == "cat" and isinstance(trans, Pipeline):
            ohe: OneHotEncoder = trans.named_steps["onehot"]
            names.extend(ohe.get_feature_names_out(cols).tolist())

    return FeatureMatrix(
        X=X,
        feature_names=names,
        row_index=work.index,
        numeric_columns=numeric_cols,
        categorical_columns=cat_cols,
    )
