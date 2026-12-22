"""Metrics, cross-validation and plots."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.preprocessing import StandardScaler
from config import RANDOM_STATE
from train import make_kmeans, map_clusters


def evaluate_model(name, y_true, y_pred):
    kw = dict(average="macro", zero_division=0)
    return {"Model": name,
            "Accuracy": accuracy_score(y_true, y_pred),
            "Precision": precision_score(y_true, y_pred, **kw),
            "Recall": recall_score(y_true, y_pred, **kw),
            "F1-Score": f1_score(y_true, y_pred, **kw)}


def _folds():
    return StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)


def cross_validate_classifiers(pipelines, X, y):
    names = {"Accuracy": "accuracy", "Precision": "precision_macro",
             "Recall": "recall_macro", "F1-Score": "f1_macro"}
    rows = []
    for model_name, pipe in pipelines.items():
        res = cross_validate(pipe, X, y, cv=_folds(),
                             scoring=list(names.values()))
        rows.append({"Model": model_name,
                     **{k: res[f"test_{v}"].mean() for k, v in names.items()}})
    return pd.DataFrame(rows)


def cross_validate_kmeans(X, y):
    rows = []
    for tr, va in _folds().split(X, y):
        scaler = StandardScaler()
        X_tr, X_va = scaler.fit_transform(X[tr]), scaler.transform(X[va])
        km = make_kmeans().fit(X_tr)
        mapping = map_clusters(km.predict(X_tr), y[tr])
        pred = np.array([mapping.get(int(c), 0) for c in km.predict(X_va)])
        rows.append(evaluate_model("K-Means", y[va], pred))
    mean = pd.DataFrame(rows).drop(columns="Model").mean()
    return pd.DataFrame([{"Model": "K-Means", **mean.to_dict()}])


def recommend_model(cv_results):
    """Best classifier by cross-validation F1 (K-Means is excluded)."""
    rows = cv_results[cv_results["Model"] != "K-Means"]
    return rows.loc[rows["F1-Score"].idxmax(), "Model"]


def save_confusion_matrix(name, y_true, y_pred, path):
    plt.figure(figsize=(8, 6))
    sns.heatmap(confusion_matrix(y_true, y_pred, labels=range(10)),
                annot=True, fmt="d", cmap="Blues")
    plt.title(f"{name} Confusion Matrix")
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.savefig(path, bbox_inches="tight")
    plt.close()
