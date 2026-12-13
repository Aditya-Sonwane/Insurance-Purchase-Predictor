import json
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict, train_test_split

from src.model import (CATEGORICAL, FEATURES, LABELS, METRICS_PATH, MODEL_PATH, MODEL_VERSION, TARGET,
                       build, candidates, load_data)

SEED = 42
TOLERANCE = 0.002   # among models within this CV AUC of the best, the simplest one is chosen
SIMPLICITY = ["Logistic Regression", "Decision Tree", "SVM (RBF)", "Random Forest", "Gradient Boosting"]
SOURCE = {"rows": 381109, "duplicates_removed": 269, "sample_rows": 30000}
BAND_CUTS = (0.05, 0.25)
TARGET_SHARE = 0.25   # comparison rule: flag the 25% of customers each model scores highest


def eda(df):
    out = {"rows": len(df), "interested_rate": float(df[TARGET].mean()),
           "age_mean": {str(k): float(v) for k, v in df.groupby(TARGET)["age"].mean().items()},
           "premium_median": {str(k): float(v) for k, v in df.groupby(TARGET)["annual_premium"].median().items()},
           "rate_by": {}}
    for c in CATEGORICAL:
        out["rate_by"][c] = {str(k): float(v) for k, v in df.groupby(c)[TARGET].mean().items()}
    out["rate_by"]["age_band"] = {str(k): float(v) for k, v in
                                  df.groupby(pd.cut(df["age"], [19, 29, 39, 49, 59, 100]), observed=True)[TARGET].mean().items()}
    return out


def main():
    warnings.filterwarnings("ignore")
    df = load_data()
    X, y = df[FEATURES], df[TARGET]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
    cv = StratifiedKFold(3, shuffle=True, random_state=SEED)

    table, fitted = [], {}
    for name, (est, grid) in candidates(SEED).items():
        gs = GridSearchCV(build(est), grid, scoring="roc_auc", cv=cv, n_jobs=-1, return_train_score=True).fit(X_tr, y_tr)
        m = gs.best_estimator_
        s = m.predict_proba(X_te)[:, 1] if hasattr(m, "predict_proba") else m.decision_function(X_te)
        pred = m.predict(X_te)
        score = (lambda d: m.predict_proba(d)[:, 1] if hasattr(m, "predict_proba") else m.decision_function(d))
        cut = np.quantile(score(X_tr), 1 - TARGET_SHARE)   # same rule for every model, set on training data only
        top = (s >= cut).astype(int)
        i = gs.best_index_
        table.append({"model": name, "best_params": {k.replace("clf__", ""): v for k, v in gs.best_params_.items()},
                      "cv_auc": float(gs.best_score_), "train_auc": float(gs.cv_results_["mean_train_score"][i]),
                      "test_accuracy": float(accuracy_score(y_te, pred)),
                      "top_accuracy": float(accuracy_score(y_te, top)),
                      "top_precision": float(precision_score(y_te, top, zero_division=0)),
                      "top_recall": float(recall_score(y_te, top, zero_division=0)),
                      "top_f1": float(f1_score(y_te, top, zero_division=0)),
                      "test_auc": float(roc_auc_score(y_te, s))})
        fitted[name] = m
        print(f"{name}: CV AUC {table[-1]['cv_auc']:.4f} train {table[-1]['train_auc']:.4f} test {table[-1]['test_auc']:.4f}")

    best_cv = max(r["cv_auc"] for r in table)
    chosen = next(n for n in SIMPLICITY if next(r for r in table if r["model"] == n)["cv_auc"] >= best_cv - TOLERANCE)
    model = fitted[chosen]
    if not hasattr(model, "predict_proba"):
        raise RuntimeError("selected model must provide probabilities")

    # Threshold chosen on out-of-fold training predictions, never on the test set.
    oof = cross_val_predict(build(model.named_steps["clf"]), X_tr, y_tr, cv=cv, method="predict_proba")[:, 1]
    grid = np.linspace(0.05, 0.6, 56)
    threshold = float(grid[int(np.argmax([f1_score(y_tr, oof >= t) for t in grid]))])

    p = model.predict_proba(X_te)[:, 1]
    final = {}
    for label, t in (("default_0.5", 0.5), ("tuned", threshold)):
        pred = (p >= t).astype(int)
        final[label] = {"threshold": t, "accuracy": float(accuracy_score(y_te, pred)),
                        "precision": float(precision_score(y_te, pred, zero_division=0)),
                        "recall": float(recall_score(y_te, pred)), "f1": float(f1_score(y_te, pred)),
                        "confusion_matrix": confusion_matrix(y_te, pred).tolist(),
                        "report": classification_report(y_te, pred, output_dict=True, zero_division=0)}
    final["auc"] = float(roc_auc_score(y_te, p))
    final["baseline_accuracy"] = float(1 - y_te.mean())

    imp = permutation_importance(model, X_te, y_te, scoring="roc_auc", n_repeats=5, random_state=SEED)
    importance = sorted(({"feature": LABELS[f], "auc_drop": float(m), "std": float(s)}
                         for f, m, s in zip(FEATURES, imp.importances_mean, imp.importances_std)),
                        key=lambda r: -r["auc_drop"])

    q = pd.Series(p)
    bands = {}
    for b, mask in (("low", p < BAND_CUTS[0]), ("medium", (p >= BAND_CUTS[0]) & (p < BAND_CUTS[1])),
                    ("high", p >= BAND_CUTS[1])):
        bands[b] = {"share": float(mask.mean()), "actual_rate": float(y_te[mask].mean()) if mask.any() else None}

    stats = {}
    for c in ("age", "annual_premium"):
        stats[c] = {"min": float(df[c].min()), "max": float(df[c].max()), "median": float(df[c].median()),
                    "p01": float(df[c].quantile(.01)), "p99": float(df[c].quantile(.99))}

    model.fit(X, y)   # final model uses all rows; the scores above are from the held-out test split
    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    METRICS_PATH.write_text(json.dumps({
        "version": MODEL_VERSION, "rows": len(df), "interested_rate": float(y.mean()), "chosen": chosen,
        "tolerance": TOLERANCE, "comparison": table, "final": final, "importance": importance,
        "bands": bands, "band_cuts": BAND_CUTS, "source": SOURCE, "eda": eda(df), "feature_stats": stats,
    }, indent=2))
    print("chosen:", chosen, "| test AUC", round(final["auc"], 4), "| tuned threshold", threshold)


if __name__ == "__main__":
    main()
