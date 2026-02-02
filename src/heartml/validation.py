import pandas as pd
from .logging_utils import get_logger

logger = get_logger(__name__)

def validate_schema(df: pd.DataFrame, schema: dict, target_col: str) -> None:
    feats = schema["features"]
    required = set(feats.get("numeric", [])) | set(feats.get("categorical", [])) | {target_col}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

def validate_constraints(df: pd.DataFrame, schema: dict) -> None:
    constraints = schema.get("constraints", {})

    if "age" in constraints and "age" in df.columns:
        mn = constraints["age"].get("min", None)
        mx = constraints["age"].get("max", None)
        if mn is not None and (df["age"] < mn).any():
            raise ValueError("Constraint failed: age below minimum")
        if mx is not None and (df["age"] > mx).any():
            raise ValueError("Constraint failed: age above maximum")

    if "sex" in constraints and "sex" in df.columns:
        allowed = constraints["sex"].get("allowed", None)
        if allowed is not None:
            bad = ~df["sex"].isin(allowed)
            if bad.any():
                raise ValueError(f"Constraint failed: sex has values outside {allowed}")

def validate_target_binary(df: pd.DataFrame, target_col: str) -> None:
    uniq = sorted(df[target_col].dropna().unique().tolist())
    if uniq not in ([0, 1], [0], [1]):
        raise ValueError(f"Target must be binary in {{0,1}}. Found: {uniq}")

def basic_data_quality(df: pd.DataFrame) -> None:
    null_rate = df.isna().mean().mean()
    logger.info(f"Approx overall missingness rate: {null_rate:.4f}")
