"""Candidate models. Every preprocessing step lives INSIDE the pipeline, so it is fitted on training folds only."""
from sklearn.calibration import CalibratedClassifierCV
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier


def candidates(seed: int = 42) -> dict:
    """name -> (pipeline, hyper-parameter grid)."""
    s = lambda est: Pipeline([("scale", StandardScaler()), ("clf", est)])
    return {
        "Dummy (most frequent)": (Pipeline([("clf", DummyClassifier(strategy="most_frequent"))]), {}),
        "Dummy (stratified)": (Pipeline([("clf", DummyClassifier(strategy="stratified", random_state=seed))]), {}),
        "Naive Bayes": (s(GaussianNB()), {}),
        "kNN": (s(KNeighborsClassifier()), {"clf__n_neighbors": [3, 5, 9, 15, 25], "clf__weights": ["uniform", "distance"]}),
        "Decision tree": (Pipeline([("clf", DecisionTreeClassifier(random_state=seed))]),
                          {"clf__max_depth": [2, 3, 4, 6, None], "clf__min_samples_leaf": [1, 5, 10]}),
        "Logistic regression": (s(LogisticRegression(max_iter=5000)), {"clf__C": [0.01, 0.1, 1, 10, 100]}),
        # probabilities via Platt-style calibration (SVC(probability=True) is deprecated in scikit-learn ≥ 1.9)
        "SVM (RBF)": (s(CalibratedClassifierCV(SVC(kernel="rbf", random_state=seed), ensemble=False)),
                      {"clf__estimator__C": [0.1, 1, 10, 100], "clf__estimator__gamma": ["scale", 0.01, 0.001]}),
        "Random forest": (Pipeline([("clf", RandomForestClassifier(n_estimators=300, random_state=seed, n_jobs=-1))]),
                          {"clf__max_features": ["sqrt", 0.3], "clf__min_samples_leaf": [1, 3]}),
    }
