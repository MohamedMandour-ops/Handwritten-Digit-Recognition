"""Streamlit dashboard: streamlit run app.py"""
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from config import MODEL_DIR, RESULTS_DIR
from multi import predict_number
from predict import load_models, predict_new_image

st.set_page_config(page_title="Digit Recognition", page_icon="🔢")
st.title("Handwritten Digit Recognition")


@st.cache_resource
def get_models():
    return load_models(Path(__file__).parent / MODEL_DIR)


try:
    models = get_models()
except FileNotFoundError:
    st.error("Models not found. Run `python main.py` first.")
    st.stop()

predict_tab, multi_tab, results_tab = st.tabs(
    ["Predict", "Multiple digits", "Model comparison"])

# Runs before the single-digit tab, so its st.stop() cannot hide this one.
with multi_tab:
    number_file = st.file_uploader("Upload an image with several digits",
                                   type=["png", "jpg", "jpeg"], key="multi")
    if number_file:
        number_image = Image.open(number_file)
        st.image(number_image, caption="Uploaded image", width=400)
        try:
            number = predict_number(number_image, models)
            st.metric("Predicted number", number or "No digits found")
        except ValueError as error:
            st.error(str(error))

with predict_tab:
    name = st.selectbox("Model", ["Automatic", "KNN", "SVM",
                                  "Logistic Regression", "Naive Bayes"])
    file = st.file_uploader("Upload an image with ONE digit",
                            type=["png", "jpg", "jpeg"])
    if file:
        image = Image.open(file)
        try:
            result = predict_new_image(image, models, name)
        except ValueError as error:
            st.error(str(error))
            st.stop()

        left, right = st.columns(2)
        left.image(image, caption="Uploaded image", width=220)
        right.image(result["processed_image"], caption="28×28 model input",
                    width=220, clamp=True)

        left, right = st.columns(2)
        left.metric(f"Classification ({result['model']})",
                    result["predicted_digit"])
        right.metric(f"K-Means (cluster {result['cluster']})",
                     result["cluster_digit"])
        if result["confidence"] is not None:
            st.write(f"Model probability: {result['confidence']:.1%}")

        if st.button("Explain with LIME (SVM)"):
            from explain import explain_prediction
            with st.spinner("Explaining..."):
                explanation = explain_prediction(result["processed_image"],
                                                 models)
            st.image(np.clip(explanation, 0, 1), width=280,
                     caption="Green supports the SVM answer, red opposes it")

with results_tab:
    results = Path(__file__).parent / RESULTS_DIR
    for title, filename in [("Test set", "model_evaluation_results.csv"),
                            ("Cross-validation", "cross_validation_results.csv")]:
        if (results / filename).exists():
            table = pd.read_csv(results / filename).set_index("Model")
            st.subheader(title)
            st.dataframe(table.style.format("{:.2%}"))
            st.bar_chart(table[["Accuracy", "F1-Score"]], stack=False)
    matrices = sorted(results.glob("confusion_*.png"))
    if matrices:
        chosen = st.selectbox("Confusion matrix", matrices,
                              format_func=lambda p: p.stem[10:].replace("_", " "))
        st.image(str(chosen))
