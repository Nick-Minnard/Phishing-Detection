# Phishing Detection (Emails)

## Overview
This project builds and evaluates machine learning models to classify emails as phishing or safe using a combination of NLP-derived features and classical ML algorithms. The main workflow lives in the notebook `Phishing Detection Nick Minnard.ipynb`.

## Dataset
- Source: Kaggle dataset “Phishing_Email.csv”
- Size: ~18K emails with two columns:
  - `Email Text`: the raw email body
  - `Email Type`: label (“Phishing Email” or “Safe Email”)

During preprocessing, the notebook:
- Removes null `Email Text` entries and duplicates
- Extracts numeric features (character counts, special-character counts, link counts)
- Applies basic NLP preprocessing (tokenization, lowercasing, stopword removal, non-word filtering, lemmatization)
- Builds TF‑IDF features (up to 2000 tokens)

## Approach
1. Feature engineering from raw text (counts, keywords).
2. TF‑IDF vectorization for text.
3. Train/test split with stratification.
4. Model training and comparison:
   - RandomForestClassifier
   - GradientBoostingClassifier
   - AdaBoostClassifier
   - KNeighborsClassifier
5. Optional class balancing with SMOTE for some experiments.
6. Feature selection experiments guided by importances and simple statistical checks (VIF/p-values).
7. Hyperparameter tuning via GridSearchCV.

## Results (at a glance)
- Best test performance reaches around the high 80% range (accuracy and F1).
- Text features (TF‑IDF) are a major contributor to performance; extensive feature selection/tuning yields marginal gains beyond that.

## Getting Started
### Prerequisites
- Python 3.9+ recommended
- Jupyter (or VS Code with Jupyter extension)

Install core dependencies:
```bash
pip install numpy pandas seaborn matplotlib scikit-learn imbalanced-learn nltk mlxtend wordcloud
```

Note on NLTK: the notebook downloads tokenizers/lexicons at runtime (punkt, stopwords, words, wordnet, averaged_perceptron_tagger). If running in a restricted environment, pre-download them:
```python
import nltk
for pkg in ["punkt", "stopwords", "words", "wordnet", "averaged_perceptron_tagger"]:
    nltk.download(pkg)
```

### Running the Notebook
1. Place `Phishing_Email.csv` in the project root (same folder as the notebook).
2. Open `Phishing Detection Nick Minnard.ipynb` in Jupyter/VS Code.
3. Run cells top-to-bottom. The notebook:
   - Cleans and engineers features
   - Builds TF‑IDF features
   - Trains and evaluates models
   - Performs simple tuning and selection experiments

If you encounter a version mismatch with scikit‑learn, ensure you’re on a recent release (the notebook avoids deprecated args).

## Repository Contents
- `Phishing Detection Nick Minnard.ipynb` — main analysis and modeling notebook
- `Phishing Detection Nick Minnard.html` — exported HTML of the notebook
- `Phishing Detection Ego Check.ipynb` — auxiliary notebook
- `dalib.py` — small helper plotting/metrics utilities
- `Phishing_Email.csv` — dataset (large file; may be ignored by Git depending on settings)

## Reproducibility Notes
- Random seeds are set in several places (`random_state=...`) to improve repeatability, but results may still vary slightly across platforms/versions.
- SMOTE and train/test splits use `random_state` for consistency.

## License
This project is for educational purposes. Check the original dataset’s license and terms of use on Kaggle before redistribution.

