"""Streamlit app: upload a table of dry bean measurements and get the bean type for every row.

Run with:  streamlit run app.py
The model (dry_bean_mlp.keras) is used exactly as saved: it contains its own
Normalization layer, so it takes the 16 raw feature values. Nothing is retrained.
If the file also has a Class column, the app compares it with the predictions.
"""
from pathlib import Path

import keras
import numpy as np
import pandas as pd
import streamlit as st

HERE = Path(__file__).parent
FEATURES = ["Area", "Perimeter", "MajorAxisLength", "MinorAxisLength",
            "AspectRation", "Eccentricity", "ConvexArea", "EquivDiameter",
            "Extent", "Solidity", "roundness", "Compactness",
            "ShapeFactor1", "ShapeFactor2", "ShapeFactor3", "ShapeFactor4"]   # "AspectRation" is the dataset's spelling
# LabelEncoder sorts the names alphabetically, so this is the output order of the model.
CLASSES = ["Barbunya", "Bombay", "Cali", "Dermason", "Horoz", "Seker", "Sira"]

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
.stat { background:#fff; border:1px solid var(--line); border-radius:18px; padding:1rem 1.2rem;
        box-shadow: 0 4px 14px rgba(91,58,158,.07); height:100%; }
.stat .v { font-size:2rem; font-weight:800; line-height:1.15; color:var(--plum); }
.stat.main { background: linear-gradient(120deg, var(--blue), var(--purple)); border:none; }
.stat.main .v, .stat.main .label { color:#fff; }
.stats { display:grid; grid-template-columns: 1.4fr 1fr 1fr 1fr; gap:.8rem; margin-bottom:1rem; }
@media (max-width: 640px) { .stats { grid-template-columns: 1fr 1fr; } }
.scroll { max-height: 460px; overflow:auto; }
.scroll table.ft th { position: sticky; top:0; background:#fff; }
table.cm { border-collapse: separate; border-spacing: 3px; width:100%; font-size:.88rem; text-align:center; }
table.cm th { color: var(--sugar); font-size:.72rem; text-transform:uppercase; letter-spacing:.04em; padding:.3rem .2rem; }
table.cm th.rowh { text-align:right; padding-right:.5rem; white-space:nowrap; }
table.cm td { border-radius:8px; padding:.5rem .2rem; font-variant-numeric: tabular-nums; font-weight:600; }
.legend { color:#6d5a6b; font-size:.82rem; margin-top:.5rem; }
.mini { background: var(--soft); border-radius:999px; height:10px; overflow:hidden; min-width:70px; }
.mini .fill { height:100%; border-radius:999px; background: linear-gradient(90deg, var(--aqua), var(--blue)); }
</style>
"""
st.markdown(STYLE, unsafe_allow_html=True)


@st.cache_resource
def load_model():
    return keras.models.load_model(HERE / "dry_bean_mlp.keras")


def card(title, body_html):
    st.markdown('<div class="card"><h3>%s</h3>%s</div>' % (title, body_html), unsafe_allow_html=True)


def note(kind, text):
    st.markdown('<div class="note %s">%s</div>' % (kind, text), unsafe_allow_html=True)


def read_table(file):
    """Read the uploaded file and return (dataframe, error text or None)."""
    df = pd.read_csv(file) if file.name.lower().endswith(".csv") else pd.read_excel(file)
    missing = [c for c in FEATURES if c not in df.columns]
    if missing:
        return df, f"Missing columns: {missing}"
    values = df[FEATURES].apply(pd.to_numeric, errors="coerce")
    if values.isnull().any().any():
        return df, "Some values are empty or not numbers."
    return df, None


def stat(label, value, main=False):
    return '<div class="stat%s"><div class="label">%s</div><div class="v">%s</div></div>' % (
        " main" if main else "", label, value)


def summary_cards(actual, predicted):
    """Overall accuracy, correct, wrong and number of rows."""
    correct = int((actual == predicted).sum())
    total = len(actual)
    html = ('<div class="stats">%s%s%s%s</div>' % (
        stat("Overall accuracy", "%.2f%%" % (100 * correct / total), main=True),
        stat("Correct", correct), stat("Wrong", total - correct), stat("Beans", total)))
    st.markdown(html, unsafe_allow_html=True)


def per_class_card(actual, predicted):
    """Actual count, predicted count, correct count and accuracy for every class."""
    rows = ""
    for name in CLASSES:
        n_actual = int((actual == name).sum())
        n_pred = int((predicted == name).sum())
        n_ok = int(((actual == name) & (predicted == name)).sum())
        acc = 100 * n_ok / n_actual if n_actual else 0
        rows += ('<tr><td><b>%s</b></td><td class="n">%d</td><td class="n">%d</td><td class="n">%d</td>'
                 '<td class="n">%s</td><td><div class="mini"><div class="fill" style="width:%.1f%%"></div></div></td></tr>'
                 % (name, n_actual, n_pred, n_ok, "%.1f%%" % acc if n_actual else "-", acc))
    html = ('<div class="tablewrap"><table class="ft"><tr><th>Class</th><th class="n">Actual</th>'
            '<th class="n">Predicted</th><th class="n">Correct</th><th class="n">Accuracy</th><th></th></tr>%s'
            '</table></div>' % rows)
    card("Per-class accuracy", html)


def confusion_card(actual, predicted):
    """Confusion matrix: rows are the actual class, columns are the predicted class."""
    counts = pd.crosstab(actual, predicted).reindex(index=CLASSES, columns=CLASSES, fill_value=0)
    head = "".join("<th>%s</th>" % name[:5] for name in CLASSES)
    rows = ""
    for a in CLASSES:
        total = counts.loc[a].sum()
        cells = ""
        for p in CLASSES:
            n = int(counts.loc[a, p])
            share = n / total if total else 0
            if a == p:      # correct: royal purple, darker when more of the class is right
                style = "background: rgba(91,58,158,%.2f); color:%s" % (0.12 + 0.88 * share, "#fff" if share > 0.45 else "#3A1735")
            elif n:         # mistakes: sugar plum
                style = "background: rgba(142,69,133,%.2f); color:#3A1735" % min(0.2 + 2.5 * share, 0.85)
            else:
                style = "background:#F6F2FA; color:#B9A9C4"
            cells += '<td style="%s">%d</td>' % (style, n)
        rows += '<tr><th class="rowh">%s</th>%s</tr>' % (a, cells)
    html = ('<div class="tablewrap"><table class="cm"><tr><th></th>%s</tr>%s</table></div>'
            '<div class="legend">Rows: actual class. Columns: predicted class. Purple on the diagonal is correct, '
            'plum off the diagonal is a mistake.</div>' % (head, rows))
    card("Confusion matrix", html)


def results_card(df, has_class):
    """Row by row results with a Correct or Wrong badge when the actual class is known."""
    rows = ""
    for number, r in df.iterrows():
        if has_class:
            ok = r["Actual"] == r["Prediction"]
            badge = '<span class="badge %s">%s</span>' % ("ok" if ok else "bad", "Correct" if ok else "Wrong")
            cells = "<td><b>%s</b></td><td><b>%s</b></td><td>%s</td>" % (r["Actual"], r["Prediction"], badge)
        else:
            cells = "<td><b>%s</b></td>" % r["Prediction"]
        rows += '<tr><td class="n">%d</td>%s<td class="n">%.1f%%</td></tr>' % (number + 1, cells, 100 * r["Confidence"])
    head = "<th>Actual</th><th>Predicted</th><th>Result</th>" if has_class else "<th>Predicted</th>"
    html = ('<div class="tablewrap scroll"><table class="ft"><tr><th class="n">#</th>%s<th class="n">Confidence</th></tr>%s'
            '</table></div>' % (head, rows))
    card("Results, row by row", html)


with st.sidebar:
    st.markdown("## How it works")
    st.markdown(
        "1. Upload a CSV or XLSX with the 16 feature columns.\n"
        "2. The trained neural network (32-16 MLP) returns a probability for each of the 7 bean types.\n"
        "3. The highest probability is the prediction, shown with its confidence.\n"
        "4. If the file has a `Class` column, the app compares it with the predictions and shows the accuracy.")
    st.markdown("## Limits")
    st.markdown(
        "- The 16 column names must match the dataset exactly, including `AspectRation`.\n"
        "- The model reaches 93.01% on the held-out test set of the dataset. Rows the model was trained on "
        "will usually score a little higher.\n"
        "- Measurements must come from the same kind of images (same camera set-up and pixel scale) as the dataset.\n"
        "- Confidence is the model's probability, not a measured accuracy.")

st.markdown('<div class="hero"><span class="tag">Neural network demo</span><h1>Dry Bean Classifier</h1>'
            '<p>Upload a table of bean measurements and the model tells you which of the 7 bean types '
            'each row is.</p></div>', unsafe_allow_html=True)

note("info", "Upload a CSV or XLSX with the 16 feature columns. Add a <b>Class</b> column to see how many "
             "predictions are right.")
file = st.file_uploader("Upload bean measurements", type=["csv", "xlsx"])

if file:
    df, error = read_table(file)
    if error:
        st.error(error)
        st.stop()

    # The model has its own Normalization layer, so the raw values go in as they are.
    values = df[FEATURES].apply(pd.to_numeric)
    proba = load_model().predict(values.to_numpy(dtype="float32"), verbose=0)
    df.insert(0, "Prediction", [CLASSES[i] for i in proba.argmax(axis=1)])
    df.insert(1, "Confidence", proba.max(axis=1).round(3))

    # Optional Class column: compare it with the predictions.
    has_class = False
    if "Class" in df.columns:
        actual = df["Class"].astype(str).str.strip().str.title()
        if actual.isin(CLASSES).all():
            has_class = True
            df.insert(0, "Actual", actual)
            df["Result"] = np.where(df["Actual"] == df["Prediction"], "Correct", "Wrong")
        else:
            unknown = sorted(set(actual[~actual.isin(CLASSES)]))[:5]
            note("warn", "<b>The Class column has labels the model does not know</b> (%s), so the accuracy is skipped. "
                         "Valid classes: %s." % (", ".join(unknown), ", ".join(CLASSES)))

    if has_class:
        summary_cards(df["Actual"], df["Prediction"])
        per_class_card(df["Actual"], df["Prediction"])
        confusion_card(df["Actual"], df["Prediction"])
    else:
        counts = df["Prediction"].value_counts()
        chips = "".join('<span class="chip">%s <b>%d</b></span>' % (name, n) for name, n in counts.items())
        card("%d beans classified" % len(df), chips)

    results_card(df, has_class)
    with st.expander("Show all columns"):
        st.dataframe(df, width="stretch")
    st.download_button("Download results", df.to_csv(index=False), "predictions.csv")

st.markdown('<div class="foot">Trained on the UCI Dry Bean dataset (Koklu and Ozkan, 2020). '
            'Accuracy note: 93.01% is measured on the dataset\'s held-out test set.</div>', unsafe_allow_html=True)
