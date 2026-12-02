# Lab 01: Machine Learning – Sentiment Analysis

**Module:** PUSL 3205 – Large Language Models and Generative AI
**Lab Sheet:** 1

## Objective
The goal of this lab was to build a basic machine learning pipeline that classifies text reviews as positive or negative. The lab covered text preprocessing, converting text into numerical features using Bag of Words, training classification models, and evaluating them with standard metrics.

## Dataset
- **Source:** UCI Machine Learning Repository – Sentiment Labelled Sentences (https://archive.ics.uci.edu/dataset/331/sentiment+labelled+sentences)
- **File used:** `imdb_labelled.txt` (IMDB movie reviews)
- **Size:** 1,000 labelled reviews (500 positive, 500 negative)
- **Labels:** 1 = positive, 0 = negative

## What I Did
1. Loaded `imdb_labelled.txt` into a pandas DataFrame and checked the class balance.
2. Cleaned and preprocessed the text: [e.g. lowercasing, removing punctuation, removing stop words].
3. Split the data into training and testing sets ([e.g. 80% / 20%]).
4. Converted the text into numerical features using the Bag of Words model (`CountVectorizer`).
5. Trained two classifiers: Logistic Regression and Support Vector Machine (SVM).
6. Evaluated both models using accuracy, precision, recall and F1-score.
7. Compared the results and tested the best model on [new example sentences].

## Tools and Libraries
- Python [version]
- pandas
- scikit-learn
- [matplotlib / seaborn, if used]
- Jupyter Notebook in VS Code

## Results

| Model | Accuracy | Precision | Recall | F1-score |
|---|---|---|---|---|
| Logistic Regression | [0.00] | [0.00] | [0.00] | [0.00] |
| SVM | [0.00] | [0.00] | [0.00] | [0.00] |

**Best model:** [Logistic Regression / SVM], because [one sentence reason, e.g. it had the highest F1-score].

## Screenshots

| Description | Image |
|---|---|
| Dataset loaded and class balance | ![Dataset](screenshots/01-dataset.png) |
| Text preprocessing | ![Preprocessing](screenshots/02-preprocessing.png) |
| Model evaluation results | ![Results](screenshots/03-results.png) |

(Replace the image file names with the actual names of your screenshots in the `screenshots/` folder.)

## Project Structure
```
Lab-01-Machine-Learning/
├── README.md
├── notebook/
│   └── [your-notebook-name].ipynb
└── screenshots/
```

## How to Run
1. Install the required libraries:
   `pip install pandas scikit-learn matplotlib notebook`
2. Download `imdb_labelled.txt` from the UCI link above and place it in a `data/` folder next to the notebook.
3. Open the notebook in `notebook/` and run all cells from top to bottom.

## What I Learned
- [One sentence about text preprocessing, e.g. how cleaning the text affects the features.]
- [One sentence about Bag of Words and its limitation, e.g. it ignores word order and meaning.]
- [One sentence about why accuracy alone is not enough and why precision, recall and F1 matter.]