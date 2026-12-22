"""Explain an SVM prediction with LIME."""
import numpy as np
from lime import lime_image
from skimage.segmentation import mark_boundaries
from config import RANDOM_STATE
from features import extract_hog_features


def grid_segments(image):
    """Split the 28x28 image into 4x4 squares."""
    rows, cols = np.indices(image.shape[:2])
    return (rows // 4) * 7 + (cols // 4)


def explain_prediction(image_28, models, num_samples=1000):
    def predict_fn(images):
        x = extract_hog_features([img.mean(axis=2) for img in images])
        return models["SVM"].predict_proba(models["scaler"].transform(x))

    rgb = np.stack([image_28.reshape(28, 28)] * 3, axis=-1)
    explainer = lime_image.LimeImageExplainer(random_state=RANDOM_STATE)
    result = explainer.explain_instance(
        rgb, predict_fn, top_labels=10, hide_color=0,
        num_samples=num_samples, segmentation_fn=grid_segments)
    label = result.top_labels[0]
    img, mask = result.get_image_and_mask(
        label, positive_only=False, num_features=10, hide_rest=False)
    return mark_boundaries(img, mask)
