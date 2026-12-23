# Handwritten Digit Recognition

A Pattern Recognition (HU103) course project that recognizes handwritten digits (0–9) using classification and clustering on a sample of 7,453 MNIST images.

## Features

- Data cleaning, normalization, standardization and HOG feature extraction
- Classification with KNN, SVM, Logistic Regression and Gaussian Naive Bayes
- Clustering with K-Means
- Separate train, validation and test sets, plus 5-fold cross-validation
- PCA dimensionality reduction (95% of variance, 1296 → 398 features)
- Training-only data augmentation
- Automatic model recommendation based on cross-validation F1-score
- Explainable AI with LIME
- Prediction on external handwritten images
- Interactive Streamlit dashboard

## Results (held-out test set, from the notebook)

| Model | Accuracy | Precision | Recall | F1-score |
|---|---|---|---|---|
| KNN | 93.36% | 93.72% | 93.22% | 93.32% |
| SVM | 96.24% | 96.27% | 96.18% | 96.20% |
| Logistic Regression | 95.77% | 95.79% | 95.71% | 95.72% |
| K-Means | 65.46% | 59.02% | 64.86% | 60.12% |
| KNN + PCA | 93.76% | 94.13% | 93.62% | 93.74% |
| SVM + PCA | 96.51% | 96.53% | 96.44% | 96.46% |

The automatic recommendation selects **SVM** (cross-validation F1-score: 96.88%).

Naive Bayes is implemented in the Python modules; run `python main.py` to get its results in `results/`.

## Project structure

| File | Purpose |
|---|---|
| `config.py` | Shared settings |
| `data.py` | Loading, cleaning and splitting |
| `preprocessing.py` | External image preprocessing |
| `features.py` | HOG features and augmentation |
| `train.py` | Tuning and training |
| `evaluate.py` | Metrics, cross-validation and plots |
| `explain.py` | LIME explanations |
| `predict.py` | Model loading and prediction |
| `main.py` | Full training pipeline |
|- `multi.py`| splits an image into digits and classifies each one, so the app can read numbers like 25.|
| `*.ipynb` | Step-by-step notebook with outputs |

## How to run

```bash
git clone https://github.com/MohamedMandour-ops/Handwritten-Digit-Recognition.git
cd Handwritten-Digit-Recognition
pip install -r requirements.txt
python main.py          # trains and saves the models
streamlit run app.py    # opens the dashboard
```

## Team

| # | Name | GitHub | Contribution |
|---|---|---|---|
| 1 | Mohamed Ali | [MohamedMandour-ops](https://github.com/MohamedMandour-ops) | |
| 2 | Ahmed Ismaiel | | |
| 3 | Mohamed Mostafa | | |
| 4 | Nour Hashem | | |
| 5 | Mohamed Salama | | |
| 6 | Mavdy Mesameh | | |
| 7 | Keroles Reda | | |
| 8 | Malak Ahmed | | |
| 9 | Nada Ahmed | | |
| 10 | Mayar Melad | | |
