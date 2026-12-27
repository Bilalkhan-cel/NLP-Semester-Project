"""Measure how good the LIME and SHAP explanations are.   Run: python evaluate.py

Uses the 20 reviews explained in the notebooks and writes four files to Results/:
  jaccard_results.csv, faithfulness_logreg.csv   Logistic Regression
  bert_jaccard.csv, bert_faithfulness.csv        DistilBERT (slow without a GPU)

Agreement (Jaccard): how many top words LIME and SHAP share.
Faithfulness: take the 5 words that most support the prediction, then
  deletion_drop     how far confidence falls when those words are removed (higher is better)
  sufficiency_drop  how far it falls when only those words are kept (lower is better)
  "Random" does the same with 5 random words, as a baseline.
"""
import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

import sentiment as sa

TOP_WORDS = 5
RANDOM_REPEATS = 30


def load_explanations(file):
    """{review_id: {"text": ..., "LIME": [(word, weight), ...], "SHAP": [...]}}"""
    table = pd.read_csv(sa.RESULTS_DIR / file, keep_default_na=False)
    reviews = {}
    for (rid, method), rows in table.sort_values("rank").groupby(["review_id", "method"], sort=False):
        review = reviews.setdefault(int(rid), {"text": rows["text"].iloc[0]})
        review[method] = list(zip(rows["feature"], rows["weight"].astype(float)))
    return reviews


def ranked_words(pairs):
    """Single words, strongest first. A word inside several features keeps its best rank."""
    ranked = []
    for feature, _ in sorted(pairs, key=lambda p: abs(p[1]), reverse=True):
        for word in sa.clean_text(str(feature)).split():
            if word not in ranked:
                ranked.append(word)
    return ranked


def agreement(reviews):
    rows = []
    for rid, review in reviews.items():
        lime, shap = ranked_words(review["LIME"]), ranked_words(review["SHAP"])
        for k in (5, 10):
            rows.append({"review_id": rid, "k": k, "jaccard": sa.jaccard(lime[:k], shap[:k]),
                         "shared": ", ".join(sorted(set(lime[:k]) & set(shap[:k])))})
    return pd.DataFrame(rows)


def faithfulness(name, reviews):
    rng = np.random.default_rng(42)
    rows = []
    for rid, review in reviews.items():
        # Each model is tested on the kind of text it was trained on
        text = sa.clean_text(review["text"]) if name == sa.LOGREG else review["text"].replace("<br />", " ")
        pieces = re.split(r"(\W+)", text)  # words, with the spaces and punctuation between them
        full = sa.predict_proba(name, [text])[0]
        predicted = int(full.argmax())
        sign = 1 if predicted == 1 else -1

        choices = {}
        for method in ("LIME", "SHAP"):
            supporting = [(f, w) for f, w in review[method] if w * sign > 0]
            choices[method] = [ranked_words(supporting)[:TOP_WORDS]]
        vocabulary = sorted({p.lower() for p in pieces if re.match(r"\w", p)})
        choices["Random"] = [rng.choice(vocabulary, min(TOP_WORDS, len(vocabulary)), replace=False)
                             for _ in range(RANDOM_REPEATS)]

        for method, picks in choices.items():
            picks = [set(p) for p in picks]
            removed = ["".join(w for w in pieces if w.lower() not in p) for p in picks]
            kept = [" ".join(w for w in pieces if w.lower() in p) for p in picks]
            confidence = sa.predict_proba(name, removed + kept)[:, predicted]
            rows.append({"review_id": rid, "method": method,
                         "deletion_drop": full[predicted] - confidence[:len(picks)].mean(),
                         "sufficiency_drop": full[predicted] - confidence[len(picks):].mean()})
    return pd.DataFrame(rows)


def save(table, path):
    table.to_csv(path, index=False)
    print("saved", path)


def main():
    parser = argparse.ArgumentParser(description="Evaluate LIME and SHAP explanations")
    parser.add_argument("--out", type=Path, default=sa.RESULTS_DIR, help="output folder")
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=True)

    reviews = dict(sorted(load_explanations("baseline_explanations.csv").items()))
    table = agreement(reviews)
    table.insert(0, "model", sa.LOGREG)
    save(table, out / "jaccard_results.csv")
    save(faithfulness(sa.LOGREG, reviews), out / "faithfulness_logreg.csv")

    if sa.BERT not in sa.available_models():
        print("DistilBERT folder not found, so its two files were not updated.")
        return
    # The notebook's SHAP scores are for word pieces. Redo them for whole words, like LIME's.
    reviews = load_explanations("distilbert_explanations.csv")
    for i, review in enumerate(reviews.values(), start=1):
        print(f"DistilBERT SHAP: review {i} of {len(reviews)}")
        review["SHAP"] = list(sa.word_scores(sa.bert_shap_values(review["text"])).items())
    save(agreement(reviews).drop(columns="shared"), out / "bert_jaccard.csv")
    save(faithfulness(sa.BERT, reviews), out / "bert_faithfulness.csv")


if __name__ == "__main__":
    main()
