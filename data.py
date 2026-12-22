"""Loading, cleaning and splitting the data."""
import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from config import DATA_PATH, RANDOM_STATE, SAMPLE_SIZE


def load_dataset(path=DATA_PATH):
    if os.path.exists(path):
        df = pd.read_csv(path)
        if "label" not in df.columns:
            df = df.rename(columns={df.columns[0]: "label"})
        return df
    try:
        from tensorflow.keras.datasets import mnist
        (X_all, y_all), _ = mnist.load_data()
    except Exception:
        from sklearn.datasets import fetch_openml
        raw = fetch_openml("mnist_784", version=1, as_frame=False)
        X_all, y_all = raw.data.reshape(-1, 28, 28), raw.target.astype(int)
    idx = np.random.RandomState(RANDOM_STATE).choice(
        len(X_all), size=min(SAMPLE_SIZE, len(X_all)), replace=False)
    df = pd.DataFrame(X_all[idx].reshape(len(idx), -1))
    df.insert(0, "label", y_all[idx])
    df.to_csv(path, index=False)
    return df


def clean_data(df):
    df = df.dropna().drop_duplicates()
    y = df["label"].astype(int)
    X = df.drop(columns=["label"])
    valid = y.between(0, 9)
    X = X.loc[valid].apply(pd.to_numeric, errors="coerce").fillna(0)
    return X, y.loc[valid]


def split_and_normalize(X, y):
    """Return train, validation and test sets with pixels scaled to 0-1."""
    X_tv, X_test, y_tv, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y)
    X_train, X_val, y_train, y_val = train_test_split(
        X_tv, y_tv, test_size=0.20, random_state=RANDOM_STATE, stratify=y_tv)
    norm = lambda a: a.to_numpy(dtype="float32") / 255.0
    return (norm(X_train), norm(X_val), norm(X_test),
            y_train.to_numpy(), y_val.to_numpy(), y_test.to_numpy())
