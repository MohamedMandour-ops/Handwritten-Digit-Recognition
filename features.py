"""HOG features and training-only data augmentation."""
import cv2
import numpy as np
from skimage.feature import hog
from config import HOG_PARAMS, RANDOM_STATE


def extract_one_hog(image):
    image = np.asarray(image, dtype=np.float32).reshape(28, 28)
    return hog(image, **HOG_PARAMS)


def extract_hog_features(images):
    return np.array([extract_one_hog(img) for img in images])


def augment_digit_image(image, rng):
    """Apply a mild, label-preserving transformation to one 28x28 digit."""
    image = np.asarray(image, dtype=np.float32).reshape(28, 28)
    angle = float(rng.uniform(-12, 12))
    scale = float(rng.uniform(0.90, 1.10))
    tx = float(rng.uniform(-2.0, 2.0))
    ty = float(rng.uniform(-2.0, 2.0))
    matrix = cv2.getRotationMatrix2D((13.5, 13.5), angle, scale)
    matrix[0, 2] += tx
    matrix[1, 2] += ty
    out = cv2.warpAffine(image, matrix, (28, 28), flags=cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    if rng.rand() < 0.25:
        noise = rng.normal(0, 0.025, out.shape).astype(np.float32)
        out = np.clip(out + noise, 0.0, 1.0)
    return out.astype(np.float32)


def augment_dataset(X, y, fraction=0.35, max_samples=5000):
    """Return X and y with augmented copies appended. Training data only."""
    rng = np.random.RandomState(RANDOM_STATE)
    n = min(int(round(len(X) * fraction)), max_samples)
    chosen = rng.choice(len(X), size=n, replace=False)
    extra = np.array([augment_digit_image(X[i], rng) for i in chosen])
    extra = extra.reshape(n, -1)
    return np.vstack([X, extra]), np.concatenate([y, y[chosen]])
