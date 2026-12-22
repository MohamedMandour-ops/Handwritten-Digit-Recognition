"""Hyperparameter tuning and model training."""
from collections import Counter
import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from config import RANDOM_STATE


def make_knn(k):
    return KNeighborsClassifier(n_neighbors=k)


def make_svm(config, probability=False):
    kernel, c = config
    return SVC(kernel=kernel, C=c, probability=probability,
               random_state=RANDOM_STATE)


def make_logistic(c):
    return LogisticRegression(C=c, max_iter=2000, solver="lbfgs",
                              random_state=RANDOM_STATE)


def make_naive_bayes(var_smoothing):
    return GaussianNB(var_smoothing=var_smoothing)


def make_kmeans():
    return KMeans(n_clusters=10, random_state=RANDOM_STATE, n_init=10)


def with_scaler(model):
    return Pipeline([("scaler", StandardScaler()), ("model", model)])


def tune(make_model, candidates, X_train, y_train, X_val, y_val):
    """Return the candidate with the best validation accuracy, and all scores."""
    scores = []
    for value in candidates:
        model = with_scaler(make_model(value)).fit(X_train, y_train)
        scores.append(accuracy_score(y_val, model.predict(X_val)))
    return candidates[int(np.argmax(scores))], list(zip(candidates, scores))


def map_clusters(clusters, labels):
    return {int(c): int(Counter(labels[clusters == c]).most_common(1)[0][0])
            for c in np.unique(clusters)}


def train_pca(X_train, y_train, best_k, best_svm):
    scaler = StandardScaler()
    pca = PCA(n_components=0.95, svd_solver="full")
    reduced = pca.fit_transform(scaler.fit_transform(X_train))
    knn = make_knn(best_k).fit(reduced, y_train)
    svm = make_svm(best_svm, probability=True).fit(reduced, y_train)
    return scaler, pca, knn, svm
