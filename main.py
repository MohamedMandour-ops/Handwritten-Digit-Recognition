"""Run the full training pipeline: python main.py"""
from pathlib import Path
import joblib
import matplotlib
matplotlib.use("Agg")
import pandas as pd
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from sklearn.preprocessing import StandardScaler

from config import MODEL_DIR, RESULTS_DIR
from data import clean_data, load_dataset, split_and_normalize
from evaluate import (cross_validate_classifiers, cross_validate_kmeans,
                      evaluate_model, recommend_model, save_confusion_matrix)
from features import augment_dataset, extract_hog_features
from predict import FILES
from train import (make_kmeans, make_knn, make_logistic, make_svm,
                   make_naive_bayes, map_clusters, train_pca, tune,
                   with_scaler)


def main():
    models_dir, results = Path(MODEL_DIR), Path(RESULTS_DIR)
    models_dir.mkdir(exist_ok=True)
    results.mkdir(exist_ok=True)

    X, y = clean_data(load_dataset())
    X_train, X_val, X_test, y_train, y_val, y_test = split_and_normalize(X, y)
    H_train, H_val, H_test = map(extract_hog_features,
                                 (X_train, X_val, X_test))

    data = (H_train, y_train, H_val, y_val)
    best_k, knn_scores = tune(make_knn, [1, 3, 5, 7, 9], *data)
    best_svm, svm_scores = tune(
        make_svm, [("linear", 0.1), ("linear", 1), ("rbf", 1), ("rbf", 10)], *data)
    best_c, log_scores = tune(make_logistic, [0.01, 0.1, 1.0, 10.0], *data)
    best_vs, nb_scores = tune(make_naive_bayes,
                              [1e-9, 1e-5, 1e-3, 1e-1], *data)
    for name, scores in [("naive_bayes", nb_scores), ("knn", knn_scores), ("svm", svm_scores),
                         ("logistic", log_scores)]:
        pd.DataFrame(scores, columns=["Params", "Validation Accuracy"]).to_csv(
            results / f"{name}_tuning_results.csv", index=False)

    cv = cross_validate_classifiers({
        "KNN": with_scaler(make_knn(best_k)),
        "SVM": with_scaler(make_svm(best_svm)),
        "Logistic Regression": with_scaler(make_logistic(best_c)),
        "Naive Bayes": with_scaler(make_naive_bayes(best_vs)),
    }, H_train, y_train)
    cv = pd.concat([cv, cross_validate_kmeans(H_train, y_train)],
                   ignore_index=True)
    recommended = recommend_model(cv)

    # Final training: train + validation + augmented copies
    import numpy as np
    X_final, y_final = augment_dataset(np.vstack([X_train, X_val]),
                                       np.concatenate([y_train, y_val]))
    H_final = extract_hog_features(X_final)
    scaler = StandardScaler()
    S_final, S_test = scaler.fit_transform(H_final), scaler.transform(H_test)

    classifiers = {
        "KNN": make_knn(best_k),
        "SVM": make_svm(best_svm, probability=True),
        "Logistic Regression": make_logistic(best_c),
        "Naive Bayes": make_naive_bayes(best_vs),
    }
    predictions = {n: m.fit(S_final, y_final).predict(S_test)
                   for n, m in classifiers.items()}

    kmeans = make_kmeans().fit(S_final)
    mapping = map_clusters(kmeans.predict(S_final), y_final)
    clusters = kmeans.predict(S_test.astype(kmeans.cluster_centers_.dtype))
    predictions["K-Means"] = np.array([mapping.get(int(c), 0) for c in clusters])

    pca_scaler, pca, knn_pca, svm_pca = train_pca(H_final, y_final,
                                                  best_k, best_svm)
    reduced = pca.transform(pca_scaler.transform(H_test))

    rows = [evaluate_model(n, y_test, p) for n, p in predictions.items()]
    rows += [evaluate_model("KNN + PCA", y_test, knn_pca.predict(reduced)),
             evaluate_model("SVM + PCA", y_test, svm_pca.predict(reduced))]
    metrics = pd.DataFrame(rows)

    for name, pred in predictions.items():
        save_confusion_matrix(name, y_test, pred,
                              results / f"confusion_{name.replace(' ', '_')}.png")
    metrics.to_csv(results / "model_evaluation_results.csv", index=False)
    cv.to_csv(results / "cross_validation_results.csv", index=False)

    saved = {**classifiers, "K-Means": kmeans, "scaler": scaler,
             "cluster_mapping": mapping, "recommendation": recommended}
    for key, filename in FILES.items():
        joblib.dump(saved[key], models_dir / filename)
    for filename, obj in [("pca_scaler.pkl", pca_scaler), ("pca_model.pkl", pca),
                          ("knn_pca_model.pkl", knn_pca),
                          ("svm_pca_model.pkl", svm_pca)]:
        joblib.dump(obj, models_dir / filename)

    print(metrics.to_string(index=False))
    print("Recommended model:", recommended)
    print("ARI:", adjusted_rand_score(y_test, clusters))
    print("NMI:", normalized_mutual_info_score(y_test, clusters))


if __name__ == "__main__":
    main()
