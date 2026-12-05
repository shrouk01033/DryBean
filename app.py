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

st.set_page_config(page_title="Dry Bean Classifier", page_icon="🫘", layout="centered",
                   initial_sidebar_state="auto")

# Colours: mosaic blue, royal purple, aqua splash, olive, banana, sugar plum, deep plum.
STYLE = """
<style>
:root { --blue:#2C6E9B; --purple:#5B3A9E; --aqua:#7FD6D1; --olive:#6B7A2F; --banana:#F6E27F;
        --sugar:#8E4585; --plum:#3A1735; --soft:#F1ECF7; --line:#E3DAEE; }
.block-container { max-width: 960px; padding-top: 2rem; padding-bottom: 3rem; }
html, body, [class*="css"] { color: var(--plum); }
.hero { background: linear-gradient(120deg, var(--blue) 0%, var(--purple) 100%); color: #fff;
        border-radius: 22px; padding: 2.2rem 2rem; margin-bottom: 1.4rem; position: relative; overflow: hidden; }
.hero:after { content:""; position:absolute; right:-40px; top:-40px; width:200px; height:200px;
              border-radius:50%; background: rgba(127,214,209,.25); }
.hero h1 { color:#fff; font-size: 2.3rem; margin: 0 0 .3rem 0; padding: 0; line-height: 1.15; }
.hero p { color: #EDE6F8; font-size: 1.05rem; margin: 0; max-width: 34rem; }
.hero .tag { display:inline-block; background: var(--banana); color: var(--plum); font-weight: 700;
             font-size: .78rem; padding: .2rem .7rem; border-radius: 999px; margin-bottom: .8rem; }
.card { background:#fff; border:1px solid var(--line); border-radius:18px; padding:1.3rem 1.4rem;
        box-shadow: 0 4px 14px rgba(91,58,158,.07); margin-bottom: 1rem; }
.card h3 { margin: 0 0 .8rem 0; font-size: 1.05rem; color: var(--purple); padding: 0; }
.label { font-size:.78rem; text-transform:uppercase; letter-spacing:.06em; color: var(--sugar); font-weight:700; }
.big { font-size: 2.8rem; font-weight: 800; line-height: 1.1; color: var(--plum); margin: .15rem 0 .6rem 0; }
.track { background: var(--soft); border-radius: 999px; height: 14px; overflow: hidden; }
.fill { height: 100%; border-radius: 999px; background: linear-gradient(90deg, var(--blue), var(--purple)); }
.fill.alt { background: linear-gradient(90deg, var(--aqua), var(--blue)); }
.fill.alt2 { background: linear-gradient(90deg, #E9D8F0, var(--sugar)); }
.conf { font-weight: 700; color: var(--purple); margin-top: .35rem; }
.row { display:grid; grid-template-columns: 6.5rem 1fr 4rem; gap:.8rem; align-items:center; margin:.55rem 0; }
.row .name { font-weight:600; } .row .pct { text-align:right; font-variant-numeric: tabular-nums; }
.badge { display:inline-block; padding:.12rem .6rem; border-radius:999px; font-size:.78rem; font-weight:700; white-space:nowrap; }
.ok { background:#E5EBCB; color:#44501B; } .bad { background: var(--sugar); color:#fff; }
.note { border-radius:14px; padding:.8rem 1rem; margin:.4rem 0 1rem 0; font-size:.95rem; }
.note.warn { background:#FCF3C4; border:1px solid var(--banana); }
.note.info { background: var(--soft); border:1px solid var(--line); }
.tablewrap { overflow-x:auto; }
table.ft { width:100%; border-collapse: collapse; font-size:.92rem; }
table.ft th { text-align:left; color: var(--sugar); font-size:.75rem; text-transform:uppercase; letter-spacing:.05em;
              padding:.4rem .6rem; border-bottom:2px solid var(--line); white-space:nowrap; }
table.ft td { padding:.45rem .6rem; border-bottom:1px solid #F1ECF7; font-variant-numeric: tabular-nums; white-space:nowrap; }
table.ft td.n { text-align:right; } table.ft th.n { text-align:right; }
table.ft tr:hover td { background:#FAF7FD; }
.chip { display:inline-block; background: var(--soft); border:1px solid var(--line); border-radius:999px;
        padding:.2rem .75rem; margin:.15rem .3rem .15rem 0; font-weight:600; }
.chip b { color: var(--purple); }
.foot { color:#6d5a6b; font-size:.85rem; margin-top:1.2rem; }
div[data-testid="stTabs"] button[role="tab"] { font-weight:700; font-size:1.02rem; }
div[data-testid="stFileUploader"] section { border-radius:16px; border:2px dashed var(--aqua); background:#fff; }
div[data-testid="stImage"] img { border-radius:14px; }
section[data-testid="stSidebar"] { background: var(--soft); }
section[data-testid="stSidebar"] h2, section[data-testid="stSidebar"] h3 { color: var(--purple); }
</style>
"""
st.markdown(STYLE, unsafe_allow_html=True)


@st.cache_resource
def load_model():
    return keras.models.load_model(HERE / "dry_bean_mlp.keras")


@st.cache_data
def load_ranges():
    """min, mean and max of every feature in the training data (duplicates removed)."""
    data = pd.read_excel(HERE / "Dry_Bean_Dataset.xlsx").drop_duplicates()
    return data[FEATURES].agg(["min", "mean", "max"]).T


def card(title, body_html):
    st.markdown('<div class="card"><h3>%s</h3>%s</div>' % (title, body_html), unsafe_allow_html=True)


def result_card(probabilities, order):
    """Big class name, confidence bar and the top 3 as horizontal bars."""
    best = order[0]
    conf = 100 * probabilities[best]
    left = ('<div class="label">Predicted type</div><div class="big">%s</div>'
            '<div class="track"><div class="fill" style="width:%.1f%%"></div></div>'
            '<div class="conf">%.1f%% confidence</div>') % (CLASSES[best], conf, conf)
    rows = ""
    for rank, i in enumerate(order[:3]):
        fill = ["", " alt", " alt2"][rank]
        rows += ('<div class="row"><div class="name">%s</div><div class="track"><div class="fill%s" '
                 'style="width:%.1f%%"></div></div><div class="pct">%.1f%%</div></div>'
                 % (CLASSES[i], fill, 100 * probabilities[i], 100 * probabilities[i]))
    st.markdown('<div class="card">%s</div>' % left, unsafe_allow_html=True)
    card("Top 3", rows)


def feature_table(features, ranges):
    """The 16 extracted values next to the dataset range, with an in-range badge. Returns how many are outside."""
    rows, outside = "", 0
    for name in FEATURES:
        value = features[name]
        low, mean, high = ranges.loc[name, "min"], ranges.loc[name, "mean"], ranges.loc[name, "max"]
        inside = low <= value <= high
        outside += 0 if inside else 1
        badge = '<span class="badge ok">In range</span>' if inside else '<span class="badge bad">Outside range</span>'
        rows += ('<tr><td><b>%s</b></td><td class="n">%.4f</td><td class="n">%.4f</td><td class="n">%.4f</td>'
                 '<td class="n">%.4f</td><td>%s</td></tr>' % (name, value, low, mean, high, badge))
    html = ('<div class="tablewrap"><table class="ft"><tr><th>Feature</th><th class="n">Extracted</th>'
            '<th class="n">Dataset min</th><th class="n">Dataset mean</th><th class="n">Dataset max</th>'
            '<th>Check</th></tr>%s</table></div>' % rows)
    card("The 16 extracted features", html)
    return outside


def note(kind, text):
    st.markdown('<div class="note %s">%s</div>' % (kind, text), unsafe_allow_html=True)


def image_mode():
    note("info", "Use one bean, reasonably centred, on a plain light background (a white sheet of paper works).")
    uploaded = st.file_uploader("Upload a photo of one bean", type=["jpg", "jpeg", "png"], key="photo")
    if uploaded is None:
        return

    # Decode the uploaded file into an OpenCV image (BGR).
    image = cv2.imdecode(np.frombuffer(uploaded.read(), np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        st.error("Could not read this file as an image.")
        return
    try:
        features, mask, scale = extract_features(image)
    except ValueError as error:
        st.error(str(error))
        return

    # Predict: 16 raw values in, 7 probabilities out.
    row = np.array([[features[name] for name in FEATURES]], dtype="float32")
    probabilities = load_model().predict(row, verbose=0)[0]
    order = np.argsort(probabilities)[::-1]

    left, right = st.columns(2)
    left.image(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), caption="Your photo", width="stretch")
    right.image(mask, caption="Segmented bean, rescaled by %.2f to the dataset's median size" % scale,
                width="stretch")

    result_card(probabilities, order)
    ranges = load_ranges()
    outside = sum(not ranges.loc[n, "min"] <= features[n] <= ranges.loc[n, "max"] for n in FEATURES)
    if outside:
        note("warn", "<b>%d of 16 features are outside the range the model was trained on</b>, so this "
                     "prediction is not reliable. Retake the photo on a plainer background." % outside)
    elif probabilities[order[0]] < 0.6:
        note("warn", "<b>The model is not sure about this bean.</b> Treat the result as a guess.")
    feature_table(features, ranges)


def table_mode():
    note("info", "Upload a CSV or XLSX with the 16 feature columns. Every row gets a prediction.")
    file = st.file_uploader("Upload bean measurements", type=["csv", "xlsx"], key="table")
    if not file:
        return
    df = pd.read_csv(file) if file.name.lower().endswith(".csv") else pd.read_excel(file)

    missing = [c for c in FEATURES if c not in df.columns]
    if missing:
        st.error(f"Missing columns: {missing}")
        return
    values = df[FEATURES].apply(pd.to_numeric, errors="coerce")
    if values.isnull().any().any():
        st.error("Some values are empty or not numbers.")
        return

    # The model has its own Normalization layer, so the raw values go in as they are.
    proba = load_model().predict(values.to_numpy(dtype="float32"), verbose=0)
    df.insert(0, "Prediction", [CLASSES[i] for i in proba.argmax(axis=1)])
    df.insert(1, "Confidence", proba.max(axis=1).round(3))

    counts = df["Prediction"].value_counts()
    chips = "".join('<span class="chip">%s <b>%d</b></span>' % (name, n) for name, n in counts.items())
    card("%d beans classified" % len(df), chips)
    st.dataframe(df, width="stretch")
    st.download_button("Download results", df.to_csv(index=False), "predictions.csv")


with st.sidebar:
    st.markdown("## How it works")
    st.markdown(
        "1. The bean is separated from the background.\n"
        "2. It is resized to the dataset's median size, because a photo has no ruler.\n"
        "3. The same 16 shape features as the dataset are measured.\n"
        "4. The trained neural network (32-16 MLP) returns a probability for each of the 7 bean types.")
    st.markdown("## Limits")
    st.markdown(
        "- One bean, centred, plain light background.\n"
        "- Top-down photos work best. Shadows and angled views distort the shape.\n"
        "- Size is normalised away, so beans that differ mostly in size (Bombay, Cali, Dermason) are often confused.\n"
        "- The model reaches 93.01% on the dataset's own features. Phone photos are not those images, "
        "so expect lower accuracy.\n"
        "- Confidence is the model's probability, not a measured accuracy.")

st.markdown('<div class="hero"><span class="tag">Neural network demo</span><h1>Dry Bean Classifier</h1>'
            '<p>Upload a photo of one bean, or a table of its measurements, and the model tells you which '
            'of the 7 bean types it is.</p></div>', unsafe_allow_html=True)

photo_tab, table_tab = st.tabs(["Bean photo", "Feature table"])
with photo_tab:
    image_mode()
with table_tab:
    table_mode()

st.markdown('<div class="foot">Trained on the UCI Dry Bean dataset (Koklu and Ozkan, 2020). '
            'Accuracy note: 93.01% is measured on the dataset, not on photos.</div>', unsafe_allow_html=True)
