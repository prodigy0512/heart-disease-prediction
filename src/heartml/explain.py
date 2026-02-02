from typing import Optional, Dict, Any
import numpy as np

def logistic_coefficients(pipeline) -> Optional[Dict[str, float]]:
    try:
        pre = pipeline.named_steps["pre"]
        clf = pipeline.named_steps["clf"]
        feat_names = pre.get_feature_names_out()
        coefs = clf.coef_.ravel()
        pairs = list(zip(feat_names, coefs))
        pairs.sort(key=lambda x: abs(x[1]), reverse=True)
        return {k: float(v) for k, v in pairs}
    except Exception:
        return None

def shap_summary_xgb(pipeline, X_sample, max_rows: int = 200) -> Dict[str, Any]:
    import shap
    pre = pipeline.named_steps["pre"]
    clf = pipeline.named_steps["clf"]

    Xp = pre.transform(X_sample.head(max_rows))
    names = pre.get_feature_names_out()

    explainer = shap.TreeExplainer(clf)
    vals = explainer.shap_values(Xp)

    imp = np.mean(np.abs(vals), axis=0)
    top_idx = np.argsort(-imp)[:20]
    return {"top_features": [{"feature": str(names[i]), "mean_abs_shap": float(imp[i])} for i in top_idx]}
