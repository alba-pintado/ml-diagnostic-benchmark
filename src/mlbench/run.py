"""Full benchmark:  python -m mlbench.run --out results --seed 42

1. Stratified 80/20 split; the test set is locked away.
2. Nested CV on the training set (outer 5×2 repeated folds evaluate, inner 5-fold GridSearch tunes, scoring = MCC).
3. The best model (highest nested-CV MCC) is tuned on the whole training set; its decision threshold is chosen
   with Youden's J on out-of-fold training predictions (never on the test set).
4. The test set is used ONCE: confusion matrix, all metrics and a McNemar test against the runner-up.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.datasets import load_breast_cancer
from sklearn.metrics import make_scorer, matthews_corrcoef, roc_auc_score
from sklearn.model_selection import (GridSearchCV, RepeatedStratifiedKFold, StratifiedKFold,
                                     cross_val_predict, train_test_split)

from .metrics import mcnemar, summary, youden_threshold
from .models import candidates
from .plots import plot_all

MCC = make_scorer(matthews_corrcoef)


def load():
    """Breast Cancer Wisconsin (Diagnostic): 569 real FNA samples, 30 nuclear features. Positive class = malignant."""
    d = load_breast_cancer(as_frame=True)
    X, y = d.data, (d.target == 0).astype(int)        # sklearn codes malignant as 0 → recode malignant = 1
    return X, y


def tuned(pipe, grid, seed):
    return GridSearchCV(pipe, grid, scoring=MCC, cv=StratifiedKFold(5, shuffle=True, random_state=seed), n_jobs=-1) \
        if grid else pipe


def nested_cv(X, y, seed):
    outer = RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=seed)
    rows = []
    for name, (pipe, grid) in candidates(seed).items():
        for k, (tr, va) in enumerate(outer.split(X, y)):
            m = clone(tuned(pipe, grid, seed)).fit(X.iloc[tr], y.iloc[tr])
            p = m.predict(X.iloc[va]); s = m.predict_proba(X.iloc[va])[:, 1]
            r = summary(y.iloc[va], p)
            r["auc"] = roc_auc_score(y.iloc[va], s) if len(set(s)) > 1 else 0.5
            rows.append({"model": name, "fold": k, **r})
        print(f"  nested CV · {name:24s} MCC = {np.mean([r['mcc'] for r in rows if r['model'] == name]):.3f}")
    return pd.DataFrame(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="results"); ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args(argv); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    X, y = load()
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=a.seed)
    print(f"Data: {len(y)} samples ({y.mean():.1%} malignant) · train {len(y_tr)} · test {len(y_te)} (locked)")

    cv = nested_cv(X_tr, y_tr, a.seed)
    cv.to_csv(out / "nested_cv_folds.csv", index=False)
    agg = cv.groupby("model")[["mcc", "balanced_accuracy", "youden", "auc", "f1", "accuracy"]].agg(["mean", "std"])
    agg.columns = [f"{m}_{s}" for m, s in agg.columns]
    agg = agg.sort_values("mcc_mean", ascending=False); agg.round(4).to_csv(out / "nested_cv_summary.csv")
    best, second = agg.index[0], agg.index[1]
    print(f"Best by nested-CV MCC: {best} (runner-up: {second})")

    models = candidates(a.seed); final = {}
    for name in (best, second):
        pipe, grid = models[name]
        m = tuned(pipe, grid, a.seed).fit(X_tr, y_tr)
        est = m.best_estimator_ if hasattr(m, "best_estimator_") else m
        oof = cross_val_predict(clone(est), X_tr, y_tr, cv=StratifiedKFold(5, shuffle=True, random_state=a.seed),
                                method="predict_proba")[:, 1]
        thr = youden_threshold(y_tr, oof)
        s_te = est.predict_proba(X_te)[:, 1]
        final[name] = {"estimator": est, "threshold": thr, "scores": s_te, "pred": (s_te >= thr).astype(int),
                       "params": getattr(m, "best_params_", {})}

    res = {"dataset": "Breast Cancer Wisconsin (Diagnostic), UCI via scikit-learn", "n": int(len(y)),
           "n_train": int(len(y_tr)), "n_test": int(len(y_te)), "seed": a.seed, "best_model": best,
           "runner_up": second, "best_params": final[best]["params"], "threshold": round(final[best]["threshold"], 4),
           "test": {k: (round(v, 4) if isinstance(v, float) else v) for k, v in summary(y_te, final[best]["pred"]).items()},
           "test_auc": round(roc_auc_score(y_te, final[best]["scores"]), 4),
           "mcnemar_vs_runner_up": mcnemar(y_te, final[best]["pred"], final[second]["pred"])}
    (out / "test_results.json").write_text(json.dumps(res, indent=2, default=str))
    plot_all(cv, agg, y_te, final, best, out)
    t = res["test"]
    print(f"TEST (used once) · {best} · threshold {res['threshold']:.3f} · MCC {t['mcc']:.3f} · sens {t['sensitivity']:.3f} "
          f"· spec {t['specificity']:.3f} · AUC {res['test_auc']:.3f}")
    print(f"McNemar vs {second}: p = {res['mcnemar_vs_runner_up']['p_value']:.3f}")
    return res


if __name__ == "__main__":
    main()
