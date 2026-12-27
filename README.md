# Explainable Sentiment Analysis

Predicts whether an IMDB movie review is positive or negative with two models, and uses LIME and SHAP to show which words led to each decision.

**See it online: https://bilalkhan-cel.github.io/NLP-Semester-Project/**

The online copy explains the whole project and has four ready reviews. To test your own review, run the app on your computer.

| Model | Accuracy (10,000 test reviews) |
|---|---|
| TF-IDF + Logistic Regression | 90.47% |
| DistilBERT (fine-tuned) | 92.44% |

## Run the app

Needs Python 3.12 or newer (tested on 3.13). On Windows:

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python app.py
```

Then open http://localhost:5000.

The fine-tuned DistilBERT model (`distilbert_imdb/`, about 270 MB) is too big for git. Copy the folder from a teammate, or create it by running `DistillBert.ipynb`. Without it the app still works, with Logistic Regression only.

## What is in this project

| Path | Purpose |
|---|---|
| `logistics_Reg.ipynb` | Part 1: loads and cleans the data, trains Logistic Regression, explains 20 reviews |
| `DistillBert.ipynb` | Part 2: fine-tunes DistilBERT, compares both models, explains the same 20 reviews (use a GPU, for example Colab) |
| `sentiment.py` | Shared code: loads the models, predicts, runs LIME and SHAP |
| `evaluate.py` | Measures how good the explanations are |
| `app.py` | Flask web app: the page, live predictions and explanations |
| `build_data.py` | Collects every number the page shows into `static/data.json` |
| `build_site.py` | Writes the online copy, which needs no Python, into `site/` |
| `templates/`, `static/` | The web page |
| `Data/` | Train (40,000) and test (10,000) reviews |
| `Models and Preprocessor/` | Saved Logistic Regression model and TF-IDF vectorizer |
| `Results/` | Metrics, predictions, explanations and evaluation tables |

## Order to run things from scratch

1. `logistics_Reg.ipynb`
2. `DistillBert.ipynb`
3. `python evaluate.py`
4. `python build_data.py`
5. `python app.py`

## Update the online copy

The website is the `gh-pages` branch. After changing the page, run `python build_site.py`, then put the contents of `site/` on that branch and push it.
