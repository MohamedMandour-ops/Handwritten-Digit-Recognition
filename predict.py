"""Load saved models and predict a new image (use this from the Streamlit app)."""
from pathlib import Path
import joblib
import numpy as np
from config import MODEL_DIR
from features import extract_one_hog
from preprocessing import preprocess_image

FILES = {"KNN": "knn_model.pkl", "SVM": "svm_model.pkl",
         "Logistic Regression": "logistic_model.pkl",
         "Naive Bayes": "naive_bayes_model.pkl",
         "K-Means": "kmeans_model.pkl", "scaler": "scaler_final.pkl",
         "cluster_mapping": "cluster_to_digit.pkl",
         "recommendation": "recommendation.pkl"}


def load_models(model_dir=MODEL_DIR):
    return {key: joblib.load(Path(model_dir) / f) for key, f in FILES.items()}


def predict_new_image(image, models, model_name="Automatic", crop_box=None):
    """Return both the classification and the clustering result."""
    if model_name == "Automatic":
        model_name = models["recommendation"]
    image_28 = preprocess_image(image, crop_box=crop_box)
    x = models["scaler"].transform(extract_one_hog(image_28).reshape(1, -1))
    model = models[model_name]
    confidence = None
    if hasattr(model, "predict_proba"):
        confidence = float(np.max(model.predict_proba(x)[0]))
    kmeans = models["K-Means"]
    cluster = int(kmeans.predict(x.astype(kmeans.cluster_centers_.dtype))[0])
    return {"model": model_name,
            "predicted_digit": int(model.predict(x)[0]),
            "confidence": confidence,
            "cluster": cluster,
            "cluster_digit": models["cluster_mapping"].get(cluster, 0),
            "processed_image": image_28}
