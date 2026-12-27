"""Collect every number and example the web page shows into static/data.json.

Run after the notebooks and evaluate.py:   python build_data.py
The page takes its numbers from this file only.
"""
import json
import re
from itertools import combinations

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix
from transformers import AutoModelForSequenceClassification

import sentiment as sa

SAMPLE = ("The acting was absolutely terrible and the plot made no sense, "
          "but the visual effects were outstanding.")
SWAP = ["I expected to hate it, but I loved every minute.",
        "I expected to love it, but I hated every minute."]
HARD = "Nothing about this film disappointed me."


RARITY_WORDS = ("the", "and", "movie", "plot", "acting", "terrible", "outstanding", "cardboard")


def rounded(value, digits=4):
    return round(float(value), digits)


def weigh(text):
    """Logistic Regression's own sum: start value + weight x TF-IDF for every word and pair."""
    model, tfidf, _ = sa.load_logreg()
    row = tfidf.transform([sa.clean_text(text)])
    names, weights = sa.feature_names(), model.coef_[0]
    parts = [{"term": names[i], "tfidf": rounded(v), "idf": rounded(tfidf.idf_[i], 2),
              "weight": rounded(weights[i], 3), "push": rounded(weights[i] * v)}
             for i, v in zip(row.indices, row.data)]
    parts.sort(key=lambda p: -abs(p["push"]))
    total = model.intercept_[0] + sum(weights[row.indices] * row.data)
    return {"start": rounded(model.intercept_[0]), "parts": parts, "total": rounded(total),
            "positive": rounded(1 / (1 + np.exp(-total)))}


def without_words(text, parts):
    """Chance of positive for every way to take the strongest words off the scale. Key: removed words in ABC order."""
    words = sorted(p["term"] for p in parts if " " not in p["term"] and abs(p["push"]) > 0.12)
    ways = [way for n in range(len(words) + 1) for way in combinations(words, n)]
    texts = [re.sub(rf"\b({'|'.join(way)})\b", "", text, flags=re.I) if way else text for way in ways]
    return {" ".join(way): rounded(p) for way, p in zip(ways, sa.logreg_proba(texts)[:, 1])}


def analyse(text, note, label=None):
    """Both predictions and all four explanations for one review."""
    result = {"text": text, "note": note, "label": label, "models": {}}
    for name in sa.available_models():
        result["models"][name] = {
            "positive": rounded(sa.predict_proba(name, [text])[0, 1]),
            "LIME": {w: rounded(s) for w, s in sa.explain_lime(name, text, 1000).items()},
            "SHAP": {w: rounded(s) for w, s in sa.explain_shap(name, text).items()}}
    return result


def cleaning_steps(text):
    steps = [("Original review", text)]
    text = text.lower()
    steps.append(("Lowercase", text))
    text = re.sub(r"<br\s*/?>", " ", text)
    steps.append(("Remove web tags", text))
    text = re.sub(r"\d+", " ", re.sub(r"[-_=+/]", " ", re.sub(r"http\S+|@\w+", " ", text)))
    steps.append(("Remove links and numbers", text))
    steps.append(("Remove punctuation", sa.clean_text(text)))
    return [{"step": s, "text": re.sub(r"\s+", " ", t).strip()} for s, t in steps]


def lime_trials(text, count=8):
    """What LIME does: hide random words, ask the model again."""
    rng = np.random.default_rng(3)
    words = text.split()
    trials = []
    for _ in range(count):
        kept = rng.random(len(words)) > rng.uniform(0.15, 0.5)
        version = " ".join(w for w, k in zip(words, kept) if k)
        trials.append({"kept": [bool(k) for k in kept],
                       "positive": {n: rounded(sa.predict_proba(n, [version])[0, 1], 3)
                                    for n in sa.available_models()}})
    return {"words": words, "trials": trials}


def attention(text):
    """How strongly each word looks at every other word, in each of DistilBERT's 6 layers."""
    _, tokenizer, device = sa.load_bert()
    # The normal model skips saving attention, so load a copy that keeps it.
    model = AutoModelForSequenceClassification.from_pretrained(sa.BERT_DIR, attn_implementation="eager")
    model.to(device).eval()
    inputs = tokenizer(text, return_tensors="pt").to(device)
    with torch.no_grad():
        layers = model(**inputs, output_attentions=True).attentions
    words = tokenizer.convert_ids_to_tokens(inputs["input_ids"][0])
    keep = [i for i, w in enumerate(words) if w.isalpha()]
    grids = []
    for layer in layers:
        grid = layer[0].mean(0).cpu().numpy()[np.ix_(keep, keep)]  # average of the 12 heads
        grids.append([[rounded(v, 3) for v in row] for row in grid / grid.sum(1, keepdims=True)])
    return {"words": [words[i] for i in keep], "layers": grids}


def loss_curve():
    notebook = json.loads((sa.ROOT / "DistillBert.ipynb").read_text(encoding="utf-8"))
    for cell in notebook["cells"]:
        for output in cell.get("outputs", []):
            table = "".join(output.get("data", {}).get("text/html", []))
            if "Training Loss" in table:
                return [[int(a), float(b)] for a, b in
                        re.findall(r"<td>(\d+)</td>\s*<td>([\d.]+)</td>", table)]
    return []


def main():
    model, tfidf, _ = sa.load_logreg()
    names, weights = sa.feature_names(), model.coef_[0]
    single = np.array([" " not in n for n in names])
    order = [i for i in np.argsort(weights) if single[i]]

    test = pd.read_csv(sa.RESULTS_DIR / "distilbert_predictions.csv")
    truth = (test["label"] == 1).to_numpy()
    logreg = sa.logreg_proba(test["text"])[:, 1] >= 0.5
    bert = (test["distilbert_pred"] == 1).to_numpy()
    logreg_right, bert_right = logreg == truth, bert == truth

    metrics = {}
    for row, name in zip(pd.read_csv(sa.RESULTS_DIR / "model_comparison.csv").to_dict("records"),
                         (sa.LOGREG, sa.BERT)):
        metrics[name] = {k: row[k] for k in row if k.startswith(("accuracy", "precision", "recall", "f1", "macro"))}
    # order: true negative, false positive, false negative, true positive
    metrics[sa.LOGREG]["confusion"] = [int(v) for v in confusion_matrix(truth, logreg).ravel()]
    metrics[sa.BERT]["confusion"] = [int(v) for v in confusion_matrix(truth, bert).ravel()]

    agreement = {sa.LOGREG: pd.read_csv(sa.RESULTS_DIR / "jaccard_results.csv"),
                 sa.BERT: pd.read_csv(sa.RESULTS_DIR / "bert_jaccard.csv")}
    faithful = {sa.LOGREG: pd.read_csv(sa.RESULTS_DIR / "faithfulness_logreg.csv"),
                sa.BERT: pd.read_csv(sa.RESULTS_DIR / "bert_faithfulness.csv")}

    cardboard = test[test["text"].str.startswith("As interesting as a sheet of cardboard")].iloc[0]
    raw = pd.read_csv(sa.DATA_DIR / "test.csv", usecols=["text"])["text"]
    messy = min((t for t in raw if "<br />" in t and re.search(r"\d", t)), key=len)
    train = pd.read_csv(sa.DATA_DIR / "train.csv", usecols=["text"])["text"]
    lengths = pd.concat([train, test["text"]]).str.split().str.len()

    sample = weigh(SAMPLE)
    data = {
        "names": {"logreg": sa.LOGREG, "bert": sa.BERT},
        "dataset": {"total": len(lengths), "train": len(train), "test": len(test),
                    "median_words": int(lengths.median()), "longest_words": int(lengths.max()),
                    "features": len(names), "overlap": int(raw.isin(set(train)).sum())},
        "cleaning": cleaning_steps(messy),
        "sample": sample | {"text": SAMPLE, "without": without_words(SAMPLE, sample["parts"])},
        "vocabulary": {"negative": [[names[i], rounded(weights[i], 2)] for i in order[:14]],
                       "positive": [[names[i], rounded(weights[i], 2)] for i in order[::-1][:14]]},
        "rarity": [[w, rounded(tfidf.idf_[tfidf.vocabulary_[w]], 2)]
                   for w in RARITY_WORDS],
        # scikit-learn: idf = ln((1 + reviews) / (1 + reviews with the word)) + 1, solved for the count
        "found_in": [round((1 + len(train)) / float(np.exp(tfidf.idf_[tfidf.vocabulary_[w]] - 1))) - 1 for w in RARITY_WORDS],
        "bert": {"layers": 6, "heads": 12, "parameters": 66_955_010, "max_tokens": 256, "epochs": 2,
                 "batch": 16, "learning_rate": "0.00002", "minutes": 9.1, "loss": loss_curve(),
                 "attention": [attention(t) for t in SWAP]},
        "swap": [{"text": t, "logreg": rounded(sa.logreg_proba([t])[0, 1]),
                  "bert": rounded(sa.bert_proba([t])[0, 1])} for t in SWAP],
        "metrics": metrics,
        "head_to_head": {"both": int((logreg_right & bert_right).sum()),
                         "only_logreg": int((logreg_right & ~bert_right).sum()),
                         "only_bert": int((~logreg_right & bert_right).sum()),
                         "neither": int((~logreg_right & ~bert_right).sum())},
        "lime": lime_trials(SAMPLE),
        "agreement": {n: {str(k): rounded(v, 3) for k, v in t.groupby("k")["jaccard"].mean().items()}
                      for n, t in agreement.items()},
        "faithfulness": {n: {m: {"deletion": rounded(r["deletion_drop"], 3), "sufficiency": rounded(r["sufficiency_drop"], 3)}
                             for m, r in t.groupby("method")[["deletion_drop", "sufficiency_drop"]].mean().iterrows()}
                         for n, t in faithful.items()},
        "examples": [
            analyse(SAMPLE, "Good and bad words in one sentence"),
            analyse(SWAP[1], "Swap two words and the meaning flips"),
            analyse(cardboard["text"], "Sarcasm, from the real test set", int(cardboard["label"])),
            analyse(HARD, "Both models get this one wrong", 1)],
    }
    path = sa.ROOT / "static" / "data.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    print("saved", path)


if __name__ == "__main__":
    main()
