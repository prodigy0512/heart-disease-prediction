from dataclasses import dataclass
from typing import Dict
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import CalibratedClassifierCV
from xgboost import XGBClassifier

from .features import FeatureSpec, build_preprocessor
from .logging_utils import get_logger

logger = get_logger(__name__)

@dataclass
class SplitData:
    X_train: pd.DataFrame
    X_val: pd.DataFrame
    X_test: pd.DataFrame
    y_train: np.ndarray
    y_val: np.ndarray
    y_test: np.ndarray

def split_data(df: pd.DataFrame, target_col: str, seed: int, test_size: float, val_size: float, stratify: bool) -> SplitData:
    X = df.drop(columns=[target_col])
    y = df[target_col].astype(int).values

    strat = y if stratify else None
    X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=test_size, random_state=seed, stratify=strat)

    strat2 = y_temp if stratify else None
    X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=val_size, random_state=seed, stratify=strat2)

    logger.info(f"Split sizes: train={X_train.shape}, val={X_val.shape}, test={X_test.shape}")
    return SplitData(X_train, X_val, X_test, y_train, y_val, y_test)

def build_logreg_pipeline(spec: FeatureSpec, params: Dict) -> Pipeline:
    pre = build_preprocessor(spec)
    clf = LogisticRegression(
        C=float(params.get("C", 1.0)),
        penalty=params.get("penalty", "l2"),
        max_iter=int(params.get("max_iter", 2000)),
        solver="lbfgs"
    )
    return Pipeline([("pre", pre), ("clf", clf)])

def build_xgb_pipeline(spec: FeatureSpec, params: Dict, seed: int) -> Pipeline:
    pre = build_preprocessor(spec)
    clf = XGBClassifier(
        n_estimators=int(params.get("n_estimators", 400)),
        max_depth=int(params.get("max_depth", 4)),
        learning_rate=float(params.get("learning_rate", 0.03)),
        subsample=float(params.get("subsample", 0.9)),
        colsample_bytree=float(params.get("colsample_bytree", 0.9)),
        reg_lambda=float(params.get("reg_lambda", 1.0)),
        min_child_weight=float(params.get("min_child_weight", 1.0)),
        random_state=seed,
        n_jobs=0,
        eval_metric="logloss"
    )
    return Pipeline([("pre", pre), ("clf", clf)])

def calibrate(model: Pipeline, X_val: pd.DataFrame, y_val: np.ndarray, method: str) -> CalibratedClassifierCV:
    cal = CalibratedClassifierCV(model, method=method, cv="prefit")
    cal.fit(X_val, y_val)
    return cal
