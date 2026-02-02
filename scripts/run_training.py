import argparse
from pathlib import Path
import json
import joblib
import mlflow

from src.heartml.io import ensure_dirs, load_csv, load_yaml, save_text
from src.heartml.validation import (
    validate_schema, validate_constraints, validate_target_binary, basic_data_quality
)
from src.heartml.train import (
    FeatureSpec, split_data, build_logreg_pipeline, build_xgb_pipeline, calibrate
)
from src.heartml.evaluate import evaluate_binary, subgroup_metrics
from src.heartml.explain import logistic_coefficients, shap_summary_xgb
from src.heartml.predict import predict_proba

def main(config_path: str):
    cfg = load_yaml(config_path)
    schema = load_yaml("configs/schema.yaml")

    seed = int(cfg["project"]["seed"])
    raw_csv = cfg["paths"]["raw_csv"]
    models_dir = cfg["paths"]["models_dir"]
    reports_dir = cfg["paths"]["reports_dir"]
    artifacts_dir = cfg["paths"]["artifacts_dir"]

    ensure_dirs(models_dir, reports_dir, artifacts_dir)

    df = load_csv(raw_csv)
    target_col = cfg["target"]["column"]

    validate_schema(df, schema, target_col)
    validate_constraints(df, schema)
    validate_target_binary(df, target_col)
    basic_data_quality(df)

    feats = schema["features"]
    spec = FeatureSpec(numeric=feats["numeric"], categorical=feats["categorical"])

    split = split_data(
        df=df,
        target_col=target_col,
        seed=seed,
        test_size=float(cfg["split"]["test_size"]),
        val_size=float(cfg["split"]["val_size"]),
        stratify=bool(cfg["split"]["stratify"]),
    )

    mlflow.set_tracking_uri(cfg["mlflow"]["tracking_uri"])
    mlflow.set_experiment(cfg["mlflow"]["experiment_name"])

    threshold = float(cfg["inference"]["decision_threshold"])
    cal_method = cfg["calibration"]["method"]

    with mlflow.start_run(run_name=f'{cfg["mlflow"]["run_name_prefix"]}_logreg'):
        logreg = build_logreg_pipeline(spec, cfg["training"]["logreg"])
        logreg.fit(split.X_train, split.y_train)

        logreg_cal = calibrate(logreg, split.X_val, split.y_val, method=cal_method)

        test_prob = predict_proba(logreg_cal, split.X_test)
        res = evaluate_binary(split.y_test, test_prob, threshold=threshold)

        mlflow.log_params(cfg["training"]["logreg"])
        mlflow.log_param("model_type", "logistic_regression")
        mlflow.log_param("calibration", cal_method)

        for k, v in res.metrics.items():
            mlflow.log_metric(f"test_{k}", float(v))
        for k, v in res.confusion.items():
            mlflow.log_metric(f"conf_{k}", float(v))

        sub = subgroup_metrics(split.X_test, split.y_test, test_prob)
        sub_path = Path(reports_dir) / "logreg_subgroups.json"
        sub_path.write_text(json.dumps(sub, indent=2))
        mlflow.log_artifact(str(sub_path))

        coefs = logistic_coefficients(logreg)
        if coefs:
            coef_path = Path(reports_dir) / "logreg_coefficients.json"
            coef_path.write_text(json.dumps(coefs, indent=2))
            mlflow.log_artifact(str(coef_path))

        model_path = Path(models_dir) / "logreg_calibrated.joblib"
        joblib.dump(logreg_cal, model_path)
        mlflow.log_artifact(str(model_path))

    with mlflow.start_run(run_name=f'{cfg["mlflow"]["run_name_prefix"]}_xgb'):
        xgb = build_xgb_pipeline(spec, cfg["training"]["xgb"], seed=seed)
        xgb.fit(split.X_train, split.y_train)

        xgb_cal = calibrate(xgb, split.X_val, split.y_val, method=cal_method)

        test_prob = predict_proba(xgb_cal, split.X_test)
        res = evaluate_binary(split.y_test, test_prob, threshold=threshold)

        mlflow.log_params(cfg["training"]["xgb"])
        mlflow.log_param("model_type", "xgboost")
        mlflow.log_param("calibration", cal_method)

        for k, v in res.metrics.items():
            mlflow.log_metric(f"test_{k}", float(v))
        for k, v in res.confusion.items():
            mlflow.log_metric(f"conf_{k}", float(v))

        sub = subgroup_metrics(split.X_test, split.y_test, test_prob)
        sub_path = Path(reports_dir) / "xgb_subgroups.json"
        sub_path.write_text(json.dumps(sub, indent=2))
        mlflow.log_artifact(str(sub_path))

        try:
            shap_sum = shap_summary_xgb(xgb, split.X_test)
            shap_path = Path(reports_dir) / "xgb_shap_summary.json"
            shap_path.write_text(json.dumps(shap_sum, indent=2))
            mlflow.log_artifact(str(shap_path))
        except Exception as e:
            note = f"SHAP failed: {type(e).__name__}: {e}"
            save_text(note, str(Path(reports_dir) / "shap_error.txt"))
            mlflow.log_artifact(str(Path(reports_dir) / "shap_error.txt"))

        model_path = Path(models_dir) / "xgb_calibrated.joblib"
        joblib.dump(xgb_cal, model_path)
        mlflow.log_artifact(str(model_path))

    print("Done. Check MLflow runs and artifacts/ for saved models and reports.")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, default="configs/config.yaml")
    args = ap.parse_args()
    main(args.config)
