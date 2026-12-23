import numpy as np
import pytest
from sklearn.datasets import make_classification
from sklearn.metrics import balanced_accuracy_score, f1_score, matthews_corrcoef
from sklearn.model_selection import cross_val_score

from mlbench.metrics import mcnemar, summary, youden_threshold
from mlbench.models import candidates
from mlbench.run import load


def test_summary_matches_course_exercise():
    # TP=40, FN=10, FP=20, TN=130 (worked example from the course notes)
    y = np.r_[np.ones(50), np.zeros(150)]
    p = np.r_[np.ones(40), np.zeros(10), np.ones(20), np.zeros(130)]
    s = summary(y, p)
    assert (s["tp"], s["fn"], s["fp"], s["tn"]) == (40, 10, 20, 130)
    assert s["sensitivity"] == pytest.approx(0.80) and s["specificity"] == pytest.approx(130 / 150)
    assert s["youden"] == pytest.approx(0.80 + 130 / 150 - 1)


def test_summary_agrees_with_sklearn():
    rng = np.random.default_rng(0); y = rng.integers(0, 2, 300); p = np.where(rng.random(300) < .8, y, 1 - y)
    s = summary(y, p)
    assert s["mcc"] == pytest.approx(matthews_corrcoef(y, p))
    assert s["f1"] == pytest.approx(f1_score(y, p))
    assert s["balanced_accuracy"] == pytest.approx(balanced_accuracy_score(y, p))


def test_mcnemar_course_example():
    # A wrong & B right in 30 cases, A right & B wrong in 12 → T = 17²/42 ≈ 6.88, p < 0.05
    y = np.zeros(42, int); a = np.r_[np.ones(30, int), np.zeros(12, int)]; b = 1 - a
    r = mcnemar(y, a, b)
    assert (r["n01"], r["n10"]) == (30, 12) and r["statistic"] == pytest.approx(289 / 42) and r["p_value"] < .05


def test_youden_threshold_separates_perfectly():
    assert 0.2 < youden_threshold([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) <= 0.8


def test_dataset_and_labels():
    X, y = load()
    assert X.shape == (569, 30) and int(y.sum()) == 212          # 212 malignant, 357 benign


def test_scaling_lives_inside_the_pipeline():
    # every scaled model must have the scaler as a pipeline step → fitted on training folds only (no leakage)
    for name, (pipe, _) in candidates().items():
        if "scale" in pipe.named_steps:
            assert list(pipe.named_steps)[0] == "scale", name


def test_dummy_is_chance_and_real_models_beat_it():
    X, y = make_classification(400, 10, n_informative=5, random_state=0)
    m = candidates()
    dummy = cross_val_score(m["Dummy (most frequent)"][0], X, y, scoring="matthews_corrcoef").mean()
    logreg = cross_val_score(m["Logistic regression"][0], X, y, scoring="matthews_corrcoef").mean()
    assert dummy == 0 and logreg > 0.5
