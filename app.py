"""Streamlit app with two modes: a photo of one dry bean, or a table of the 16 features.

Run with:  streamlit run app.py
The model (dry_bean_mlp.keras) is used exactly as saved: it contains its own
Normalization layer, so it takes the 16 raw feature values. Nothing is retrained.
"""
from pathlib import Path

import cv2
import keras
import numpy as np
import pandas as pd
import streamlit as st

from bean_features import FEATURE_NAMES, extract_features

HERE = Path(__file__).parent
# LabelEncoder sorts the names alphabetically, so this is the output order of the model.
CLASSES = ["Barbunya", "Bombay", "Cali", "Dermason", "Horoz", "Seker", "Sira"]
FEATURES = FEATURE_NAMES   # "AspectRation" is spelled like this in the UCI dataset

st.set_page_config(page_title="Dry Bean Classifier", page_icon="🫘", layout="wide")


@st.cache_resource
def load_model():
    return keras.models.load_model(HERE / "dry_bean_mlp.keras")


@st.cache_data
def load_ranges():
    """min, mean and max of every feature in the training data (duplicates removed)."""
    data = pd.read_excel(HERE / "Dry_Bean_Dataset.xlsx").drop_duplicates()
    return data[FEATURES].agg(["min", "mean", "max"]).T




def image_mode():
    st.info("Use one bean, reasonably centred, on a plain light background (a white sheet of paper works).")
    uploaded = st.file_uploader("Photo of a bean", type=["jpg", "jpeg", "png"])

    if uploaded is not None:
        # Decode the uploaded file into an OpenCV image (BGR).
        image = cv2.imdecode(np.frombuffer(uploaded.read(), np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            st.error("Could not read this file as an image.")
            st.stop()

        try:
            features, mask, scale = extract_features(image)
        except ValueError as error:
            st.error(str(error))
            st.stop()

        # Predict: 16 raw values in, 7 probabilities out.
        model = load_model()
        row = np.array([[features[name] for name in FEATURE_NAMES]], dtype="float32")
        probabilities = model.predict(row, verbose=0)[0]
        order = np.argsort(probabilities)[::-1]

        # Feature table with the dataset range, so the result can be checked.
        ranges = load_ranges()
        table = pd.DataFrame({
            "Feature": FEATURE_NAMES,
            "Extracted": [features[n] for n in FEATURE_NAMES],
            "Dataset min": ranges["min"].values,
            "Dataset mean": ranges["mean"].values,
            "Dataset max": ranges["max"].values,
        })
        table["In dataset range"] = np.where(
            (table["Extracted"] >= table["Dataset min"]) & (table["Extracted"] <= table["Dataset max"]), "yes", "NO")

        # Show the segmentation so the user can see what was measured.
        left, right = st.columns(2)
        left.image(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), caption="Your photo", width="stretch")
        right.image(mask, caption="Segmented bean (scaled by %.2f to the dataset's median size)" % scale,
                    width="stretch")

        st.subheader("Prediction")
        best = order[0]
        c1, c2 = st.columns(2)
        c1.metric("Predicted type", CLASSES[best])
        c2.metric("Confidence", "%.1f%%" % (100 * probabilities[best]))

        top3 = pd.DataFrame({
            "Rank": [1, 2, 3],
            "Bean type": [CLASSES[i] for i in order[:3]],
            "Probability": ["%.1f%%" % (100 * probabilities[i]) for i in order[:3]],
        })
        st.table(top3.set_index("Rank"))

        if (table["In dataset range"] == "NO").any():
            st.warning("Some features are outside the range the model was trained on, so this "
                       "prediction is not reliable. Retake the photo on a plainer background.")
        elif probabilities[best] < 0.6:
            st.warning("The model is not sure about this bean. Treat the result as a guess.")

        st.subheader("The 16 extracted features")
        st.dataframe(table.style.format({"Extracted": "{:.4f}", "Dataset min": "{:.4f}",
                                         "Dataset mean": "{:.4f}", "Dataset max": "{:.4f}"}),
                     hide_index=True, width="stretch")

    st.caption("Accuracy note: the model reaches 93.01% on the dataset's own images. Phone photos are "
               "not those images, so expect lower accuracy here. The size of the bean is normalised "
               "(the photo has no ruler), so the model relies mostly on shape.")


def table_mode():
    st.info("Upload a CSV or XLSX with the 16 feature columns. Every row gets a prediction.")
    file = st.file_uploader("Upload bean measurements", type=["csv", "xlsx"])
    if not file:
        return
    df = pd.read_csv(file) if file.name.lower().endswith(".csv") else pd.read_excel(file)

    missing = [c for c in FEATURES if c not in df.columns]
    if missing:
        st.error(f"Missing columns: {missing}")
        st.stop()
    values = df[FEATURES].apply(pd.to_numeric, errors="coerce")
    if values.isnull().any().any():
        st.error("Some values are empty or not numbers.")
        st.stop()

    # The model has its own Normalization layer, so the raw values go in as they are.
    proba = load_model().predict(values.to_numpy(dtype="float32"), verbose=0)
    df.insert(0, "Prediction", [CLASSES[i] for i in proba.argmax(axis=1)])
    df.insert(1, "Confidence", proba.max(axis=1).round(3))
    st.dataframe(df)
    st.download_button("Download results", df.to_csv(index=False), "predictions.csv")


st.title("Dry Bean Classifier")
mode = st.radio("Mode", ["صورة حبة", "جدول features"], horizontal=True)
if mode == "صورة حبة":
    image_mode()
else:
    table_mode()
