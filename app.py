import html, os, pickle, re
import altair as alt
import numpy as np
import pandas as pd
import shap
import streamlit as st
from lime.lime_text import LimeTextExplainer

DATA = os.environ.get("DATA_DIR", "." if os.path.exists("logistic_model.pkl") else "NLP-Semester-Project")
BERT = os.environ.get("BERT_DIR", "distilbert_imdb")

st.set_page_config(page_title="Explainable Sentiment Analysis", layout="wide")


def clean_text(text):  # same as Member 1's notebook
    text = text.lower()
    text = re.sub(r"<br\s*/?>", " ", text)
    text = re.sub(r"http\S+|@\w+", " ", text)
    text = re.sub(r"[-_=+/]", " ", text)
    text = re.sub(r"\d+", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


@st.cache_resource
def load_logreg():
    with open(f"{DATA}/logistic_model.pkl", "rb") as f:
        model = pickle.load(f)
    with open(f"{DATA}/tfidf_vectorizer.pkl", "rb") as f:
        tfidf = pickle.load(f)
    background = tfidf.transform(pd.read_csv(f"{DATA}/train.csv", nrows=100)["clean_text"])
    return model, tfidf, shap.LinearExplainer(model, background)


@st.cache_resource
def load_bert():
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(BERT)
    model = AutoModelForSequenceClassification.from_pretrained(BERT).eval()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return model.to(device), tokenizer, device


def logreg_proba(texts):
    model, tfidf, _ = load_logreg()
    return model.predict_proba(tfidf.transform([clean_text(str(t)) for t in texts]))


def bert_proba(texts):
    import torch
    model, tokenizer, device = load_bert()
    texts = [str(t).replace("<br />", " ") for t in texts]
    out = []
    for i in range(0, len(texts), 32):
        enc = tokenizer(texts[i:i + 32], truncation=True, max_length=256,
                        padding=True, return_tensors="pt").to(device)
        with torch.no_grad():
            out.append(model(**enc).logits.softmax(-1).cpu().numpy())
    return np.vstack(out)


def word_scores(pairs):
    """Turn (feature, weight) pairs into one score per cleaned word.
    A two-word phrase shares its weight between both words."""
    scores = {}
    for feature, weight in pairs:
        words = clean_text(str(feature)).split()
        for w in words:
            scores[w] = scores.get(w, 0.0) + float(weight) / len(words)
    return scores


@st.cache_data(show_spinner=False)
def explain_lime(name, text, samples):
    predict = logreg_proba if name == "Logistic Regression" else bert_proba
    explainer = LimeTextExplainer(class_names=["negative", "positive"], random_state=42)
    exp = explainer.explain_instance(text, predict, num_features=20, num_samples=samples)
    return word_scores(exp.as_list())


@st.cache_data(show_spinner=False)
def explain_shap(name, text):
    if name == "Logistic Regression":
        _, tfidf, explainer = load_logreg()
        X = tfidf.transform([clean_text(text)])
        values = explainer.shap_values(X)[0]
        features = tfidf.get_feature_names_out()
        return word_scores((features[i], values[i]) for i in X.indices)
    # Mask whole words (not sub-word pieces) so the result is comparable with LIME
    explainer = shap.Explainer(bert_proba, shap.maskers.Text(r"\W+"),
                               output_names=["negative", "positive"])
    result = explainer([text.replace("<br />", " ")], max_evals=600)
    return word_scores(zip(result.data[0], result.values[0][:, 1]))


def top(scores, k):
    return sorted(scores, key=lambda w: abs(scores[w]), reverse=True)[:k]


def highlight(text, scores, words):
    biggest = max((abs(scores[w]) for w in words), default=1) or 1
    out = []
    for piece in re.split(r"([A-Za-z]+)", text.replace("<br />", " ")):
        w = piece.lower()
        if w in words:
            colour = "46,160,67" if scores[w] > 0 else "218,54,51"
            alpha = 0.25 + 0.65 * abs(scores[w]) / biggest
            out.append(f'<span style="background:rgba({colour},{alpha:.2f});border-radius:3px">'
                       f'{html.escape(piece)}</span>')
        else:
            out.append(html.escape(piece).replace("$", "&#36;"))
    return f'<div style="line-height:1.9">{"".join(out)}</div>'


st.title("Explainable Sentiment Analysis")
analyse_tab, results_tab = st.tabs(["Analyse a review", "Evaluation results"])

with analyse_tab:
    names = ["Logistic Regression"]
    if os.path.isdir(BERT):
        names.append("DistilBERT")
    else:
        st.info("DistilBERT is not loaded yet: add the 'distilbert_imdb' folder to enable it.")

    with st.form("review"):
        text = st.text_area("Movie review", height=150,
                            value="The acting was absolutely terrible and the plot made no sense, "
                                  "but the visual effects were outstanding.")
        k = st.slider("Words to show", 3, 15, 8)
        samples = st.select_slider("LIME samples (more is steadier but slower)",
                                   [500, 1000, 2000, 5000], value=1000)
        if st.form_submit_button("Analyse"):
            st.session_state.query = (text.strip(), k, samples)

    if "query" in st.session_state:
        text, k, samples = st.session_state.query
        if not clean_text(text):
            st.warning("Type a review with some English words in it.")
            st.stop()
        for column, name in zip(st.columns(len(names)), names):
            with column:
                st.header(name)
                p = float((logreg_proba if name == "Logistic Regression" else bert_proba)([text])[0, 1])
                st.metric("Prediction", "Positive" if p >= 0.5 else "Negative",
                          f"{max(p, 1 - p):.1%} confidence", delta_color="off")
                if name == "DistilBERT":
                    st.caption("DistilBERT reads only the first 256 tokens of a review.")
                with st.spinner("Explaining..."):
                    methods = {"LIME": explain_lime(name, text, samples),
                               "SHAP": explain_shap(name, text)}
                picks = {m: top(s, k) for m, s in methods.items()}
                a, b = set(picks["LIME"]), set(picks["SHAP"])
                st.metric(f"LIME vs SHAP agreement (Jaccard, top {k})",
                          f"{len(a & b) / max(len(a | b), 1):.2f}")
                st.caption("Green pushes towards positive, red towards negative.")
                for method, tab in zip(methods, st.tabs(list(methods))):
                    with tab:
                        scores = methods[method]
                        st.markdown(highlight(text, scores, set(picks[method])), unsafe_allow_html=True)
                        chart = pd.DataFrame({"word": picks[method],
                                              "weight": [scores[w] for w in picks[method]]})
                        st.altair_chart(alt.Chart(chart).mark_bar().encode(
                            x="weight:Q", y=alt.Y("word:N", sort=None),
                            color=alt.condition("datum.weight > 0", alt.value("#2ea043"),
                                                alt.value("#da3633"))))
                st.write("**Shared words:**", ", ".join(sorted(a & b)) or "none")

with results_tab:
    st.subheader("Model performance (10,000 test reviews)")
    st.dataframe(pd.read_csv(f"{DATA}/model_comparison.csv"), hide_index=True)
    st.image(f"{DATA}/confusion_matrix.png", caption="DistilBERT confusion matrix", width=450)
    st.subheader("Explanation quality (20 reviews)")
    tables = []
    if os.path.exists("jaccard_results.csv"):
        j = pd.read_csv("jaccard_results.csv")
        tables.append(j[~j["model"].str.contains("bert", case=False)])  # drop old provisional rows
    if os.path.exists("bert_jaccard.csv"):
        tables.append(pd.read_csv("bert_jaccard.csv").assign(model="DistilBERT"))
    if tables:
        st.write("Mean Jaccard between LIME and SHAP")
        st.dataframe(pd.concat(tables).pivot_table(index="model", columns="k", values="jaccard").round(3))
    for name, path in [("Logistic Regression", "faithfulness_logreg.csv"),
                       ("DistilBERT", "bert_faithfulness.csv")]:
        if os.path.exists(path):
            f = pd.read_csv(path)
            st.write(f"Deletion and sufficiency, {name}")
            st.dataframe(f.groupby("method")[["deletion_drop", "sufficiency_drop"]].mean().round(3))
