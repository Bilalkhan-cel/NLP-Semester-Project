"""The web app.   Run: python app.py   then open http://localhost:5000"""
import json
from functools import lru_cache
from threading import Lock, Thread

from flask import Flask, abort, jsonify, render_template, request

import sentiment as sa

MAX_LETTERS = 5000
MODELS = {"logreg": sa.LOGREG, "bert": sa.BERT}
REPO = "https://github.com/Bilalkhan-cel/NLP-Semester-Project"

app = Flask(__name__)
app.config["TEMPLATES_AUTO_RELOAD"] = True  # edit a page, refresh the browser, see the change
app.template_filter("count")(lambda n: f"{n:,}")
app.template_filter("percent")(lambda p, digits=1: f"{p * 100:.{digits}f}%")
model_lock = Lock()  # one heavy calculation at a time


def page(online=False):
    """The whole page. online=True is the copy for GitHub Pages, which cannot run the models."""
    data = json.loads((sa.ROOT / "static" / "data.json").read_text(encoding="utf-8"))
    return render_template("index.html", d=data, LOGREG=sa.LOGREG, BERT=sa.BERT, REPO=REPO, online=online)


@app.get("/")
def home():
    return page()


def read_text():
    data = request.get_json(silent=True)
    text = data.get("text") if isinstance(data, dict) else None
    if not isinstance(text, str) or not sa.clean_text(text):
        abort(400, "Type a review with some English words in it.")
    if len(text) > MAX_LETTERS:
        abort(400, f"That review is too long. Keep it under {MAX_LETTERS:,} letters.")
    return text, data


@app.post("/api/predict")
def predict():
    """Chance that the review is positive, from each model. Null if a model is not installed."""
    text, _ = read_text()
    installed = sa.available_models()
    with model_lock:
        return jsonify({key: float(sa.predict_proba(name, [text])[0, 1]) if name in installed else None
                        for key, name in MODELS.items()})


@lru_cache(maxsize=256)
def explain_words(key, method, text):
    if method == "LIME":
        return sa.explain_lime(MODELS[key], text, 1000 if key == "logreg" else 300)
    return sa.explain_shap(MODELS[key], text)


@app.post("/api/explain")
def explain():
    """One score per word: above zero pushes towards positive, below zero towards negative."""
    text, data = read_text()
    key, method = data.get("model"), data.get("method")
    if key not in MODELS or method not in ("LIME", "SHAP"):
        abort(400, "Choose a model (logreg or bert) and a method (LIME or SHAP).")
    if MODELS[key] not in sa.available_models():
        abort(503, "DistilBERT is not installed on this computer. See README.md.")
    with model_lock:
        return jsonify(explain_words(key, method, text))


@app.errorhandler(400)
@app.errorhandler(503)
def show_error(error):
    return jsonify(error=error.description), error.code


def warm_up():
    """Load the models in the background so the first visitor does not wait."""
    with model_lock:
        sa.feature_names()
        for name in sa.available_models():
            sa.predict_proba(name, ["A good film."])


if __name__ == "__main__":
    Thread(target=warm_up, daemon=True).start()
    app.run(port=5000)
