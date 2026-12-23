"""Metrics written out explicitly (and checked against scikit-learn in the tests)."""
from __future__ import annotations

import math

import numpy as np
from scipy.stats import chi2


def confusion(y_true, y_pred) -> dict:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    return {"tp": int(((y_true == 1) & (y_pred == 1)).sum()), "tn": int(((y_true == 0) & (y_pred == 0)).sum()),
            "fp": int(((y_true == 0) & (y_pred == 1)).sum()), "fn": int(((y_true == 1) & (y_pred == 0)).sum())}


def _div(a, b):
    return a / b if b else float("nan")


def summary(y_true, y_pred) -> dict:
    """Sensitivity, specificity, PPV, NPV, accuracy, balanced accuracy, Youden's J, F1 and MCC."""
    c = confusion(y_true, y_pred); tp, tn, fp, fn = c["tp"], c["tn"], c["fp"], c["fn"]
    sens, spec = _div(tp, tp + fn), _div(tn, tn + fp)
    ppv, npv = _div(tp, tp + fp), _div(tn, tn + fn)
    den = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return {**c, "sensitivity": sens, "specificity": spec, "ppv": ppv, "npv": npv,
            "accuracy": (tp + tn) / (tp + tn + fp + fn), "balanced_accuracy": (sens + spec) / 2,
            "youden": sens + spec - 1, "f1": _div(2 * tp, 2 * tp + fp + fn),
            "mcc": _div(tp * tn - fp * fn, den) if den else 0.0}


def mcnemar(y_true, pred_a, pred_b) -> dict:
    """McNemar test with continuity correction on the samples where the two classifiers disagree."""
    y, a, b = map(np.asarray, (y_true, pred_a, pred_b))
    n01 = int(((a != y) & (b == y)).sum())    # A wrong, B right
    n10 = int(((a == y) & (b != y)).sum())    # A right, B wrong
    if n01 + n10 == 0:
        return {"n01": 0, "n10": 0, "statistic": 0.0, "p_value": 1.0}
    stat = (abs(n01 - n10) - 1) ** 2 / (n01 + n10)
    return {"n01": n01, "n10": n10, "statistic": stat, "p_value": float(chi2.sf(stat, 1))}


def youden_threshold(y_true, scores) -> float:
    """Probability cut-off that maximises sensitivity + specificity − 1."""
    from sklearn.metrics import roc_curve
    fpr, tpr, thr = roc_curve(y_true, scores)
    return float(np.clip(thr[np.argmax(tpr - fpr)], 0, 1))
