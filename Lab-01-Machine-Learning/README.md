# Lab Sheet 01: Sentiment Analysis

## Overview

This lab builds a sentiment classifier that labels a sentence as positive (1) or negative (0). It uses the UCI *Sentiment Labelled Sentences* dataset and covers the full workflow: loading the data, cleaning it, exploring it, turning text into features, training models, and evaluating them on unseen data.

## Dataset

- **Source:** UCI Machine Learning Repository, Sentiment Labelled Sentences (https://archive.ics.uci.edu/dataset/331/sentiment%2Blabelled%2Bsentences)
- **Files:** `imdb_labelled.txt`, `amazon_cells_labelled.txt`, `yelp_labelled.txt`
- **Size:** 1,000 sentences per file (500 positive, 500 negative)
- **Default used:** `imdb_labelled.txt`. To use all 3,000 sentences, set `SOURCES = ["imdb", "amazon", "yelp"]` in the Settings cell.

## Method

1. **Loading:** files are read with `quoting=csv.QUOTE_NONE`. Default `pd.read_csv` silently drops rows from the IMDB file (748 of 1,000), so the notebook also checks that each file has 1,000 rows.
2. **Cleaning:** 3 duplicate sentences are removed so the same sentence can't appear in both train and test. Contractions are expanded (for example, "didn't" becomes "did not") so that negation is kept.
3. **Exploration:** class balance, sentence lengths and frequent words. Stop words are removed only when counting frequent words, never from the training text.
4. **Split:** 80% train / 20% test, with a fixed seed (`random_state=42`).
5. **Features:** a bag-of-words vectorizer fitted on the training data only, to avoid data leakage. A TF-IDF comparison is included.
6. **Models:** Logistic Regression, Linear SVM and Multinomial Naive Bayes. The final model is chosen by cross-validation on the training set, not by looking at the test set.
7. **Evaluation:** accuracy, precision, recall, F1 and a confusion matrix on the test set. The metrics are also checked by hand against scikit-learn.
8. **Try your own sentences:** edit `my_sentence = "..."` in Section 8 to test the final model.

## Results (IMDB file, 797 train / 200 test)

| Model | Test accuracy | F1 |
|---|---|---|
| Logistic Regression | 0.770 | 0.772 |
| Linear SVM | 0.745 | 0.738 |
| Multinomial Naive Bayes (final) | 0.810 | 0.810 |

The test set has only 200 sentences, so differences of a few points are mostly noise.

## How to run (Windows, VS Code, PowerShell)

1. Put the notebook in `D:\PUSL3205\lab1` and open PowerShell there:
   ```powershell
   cd D:\PUSL3205\lab1
   ```
2. Create and activate a virtual environment:
   ```powershell
   py -3.13 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
   If scripts are blocked, run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` and activate again.
3. Install the libraries:
   ```powershell
   python -m pip install --no-cache-dir pandas numpy nltk scikit-learn matplotlib seaborn ipykernel jinja2
   ```
4. Open the folder in VS Code with `code .`, open the notebook, choose the `.venv` kernel, and click **Run All**.

## Files and folders

| Item | Purpose |
|---|---|
| `PUSL3205_Lab1_Sentiment_Analysis.ipynb` | The lab notebook |
| `data/` | Dataset files, downloaded automatically on the first run |
| `nltk_data/` | NLTK stop-word list, downloaded automatically on the first run |
| `.venv/` | Python virtual environment (not for submission) |

## Troubleshooting

- **The download cell fails:** download the zip manually from the UCI link above, unzip it, and copy the three `*_labelled.txt` files into the `data` folder. Then Run All again.
- **Results differ between runs:** they shouldn't, because the seed is fixed. Changing `SOURCES` or `TEST_SIZE` will change them.
- **Clean re-run:** click **Clear All Outputs**, then **Restart**, then **Run All**.

## Requirements

Python 3.13, pandas, numpy, nltk, scikit-learn, matplotlib, seaborn, ipykernel, jinja2
