"""Models and explanations. No user interface code lives here.

Used by app.py (the web page) and evaluate.py (the evaluation results).
"""
import pickle
import re
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import shap
from lime.lime_text import LimeTextExplainer

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "Data"
MODEL_DIR = ROOT / "Models and Preprocessor"
RESULTS_DIR = ROOT / "Results"
BERT_DIR = ROOT / "distilbert_imdb"

LOGREG = "Logistic Regression"
BERT = "DistilBERT"


def available_models():
    """DistilBERT is too big for git, so it may be missing on a fresh copy."""
    return [LOGREG, BERT] if (BERT_DIR / "model.safetensors").exists() else [LOGREG]


def clean_text(text):
    """Same rules as logistics_Reg.ipynb. The model was trained on text cleaned this way."""
    text = text.lower()
    text = re.sub(r"<br\s*/?>", " ", text)
    text = re.sub(r"http\S+|@\w+", " ", text)
    text = re.sub(r"[-_=+/]", " ", text)
    text = re.sub(r"\d+", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


# ---------- models ----------

@lru_cache(maxsize=1)
def load_logreg():
    with open(MODEL_DIR / "logistic_model.pkl", "rb") as f:
        model = pickle.load(f)
    with open(MODEL_DIR / "tfidf_vectorizer.pkl", "rb") as f:
        tfidf = pickle.load(f)
    background = tfidf.transform(pd.read_csv(DATA_DIR / "train.csv", nrows=100)["clean_text"])
    return model, tfidf, shap.LinearExplainer(model, background)


@lru_cache(maxsize=1)
def feature_names():
    """The 2 million words and word pairs the vectorizer knows. Slow to build, so keep it."""
    return load_logreg()[1].get_feature_names_out()


@lru_cache(maxsize=1)
def load_bert():
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(BERT_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(BERT_DIR).eval()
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


def predict_proba(name, texts):
    """One row per text: [probability negative, probability positive]."""
    return logreg_proba(texts) if name == LOGREG else bert_proba(texts)


# ---------- explanations ----------

def word_scores(pairs):
    """Turn (feature, weight) pairs into one score per cleaned word.
    A two-word phrase shares its weight between both words."""
    scores = {}
    for feature, weight in pairs:
        words = clean_text(str(feature)).split()
        for w in words:
            scores[w] = scores.get(w, 0.0) + float(weight) / len(words)
    return scores


def top_words(scores, k):
    return sorted(scores, key=lambda w: abs(scores[w]), reverse=True)[:k]


def explain_lime(name, text, samples=1000):
    explainer = LimeTextExplainer(class_names=["negative", "positive"], random_state=42)
    exp = explainer.explain_instance(text, lambda texts: predict_proba(name, texts),
                                     num_features=20, num_samples=samples)
    return word_scores(exp.as_list())


def explain_shap(name, text):
    if name == LOGREG:
        _, tfidf, explainer = load_logreg()
        X = tfidf.transform([clean_text(text)])
        values = explainer.shap_values(X)[0]
        features = feature_names()
        return word_scores((features[i], values[i]) for i in X.indices)
    return word_scores(bert_shap_values(text))


def bert_shap_values(text):
    """(word, weight) pairs. Hides whole words, not word pieces, so it compares fairly with LIME."""
    explainer = shap.Explainer(bert_proba, shap.maskers.Text(r"\W+"),
                               output_names=["negative", "positive"])
    result = explainer([text.replace("<br />", " ")], max_evals=600, silent=True)
    return list(zip(result.data[0], result.values[0][:, 1]))


def jaccard(a, b):
    """Overlap between two word lists: 0 = nothing shared, 1 = identical."""
    a, b = set(a), set(b)
    return len(a & b) / max(len(a | b), 1)
