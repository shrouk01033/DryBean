# Dry Bean Classification with Neural Networks

![Python](https://img.shields.io/badge/Python-3.11%2B-blue) ![Keras](https://img.shields.io/badge/Keras-TensorFlow-red) ![Task](https://img.shields.io/badge/Task-Multi--class%20classification-green)

A multi-class neural network (MLP) built with Keras that predicts the type of a dry bean from 16 shape measurements taken from images. The project covers the full workflow: Keras Sequential models, scikit-learn integration, cross validation, grid search, checkpoints, dropout and early stopping.

## Table of contents

1. [Problem statement](#problem-statement)
2. [Dataset](#dataset)
3. [Project workflow](#project-workflow)
4. [Model](#model)
5. [Experiments](#experiments)
6. [Results](#results)
7. [Error analysis](#error-analysis)
8. [Limitations and future work](#limitations-and-future-work)
9. [Repository structure](#repository-structure)
10. [How to run](#how-to-run)
11. [Web app](#web-app)
12. [Tools](#tools)
13. [Reference](#reference)

## Problem statement

Sorting dry beans by type is usually done by hand, which is slow and inconsistent. The goal is to train a neural network that takes the geometric measurements of a bean (size, shape and roundness features) and predicts which of 7 registered bean types it belongs to.

## Dataset

- **Source:** [UCI Dry Bean Dataset](https://archive.ics.uci.edu/dataset/602/dry+bean+dataset) (Koklu and Ozkan, 2020)
- **Samples:** 13,611 rows, 13,543 unique beans after removing 68 duplicate rows
- **Features:** 16 numeric shape features, for example Area, Perimeter, MajorAxisLength, MinorAxisLength, AspectRatio, Eccentricity, ConvexArea, EquivDiameter, Extent, Solidity, roundness, Compactness and ShapeFactor1 to 4
- **Target:** 7 classes: Barbunya, Bombay, Cali, Dermason, Horoz, Seker, Sira
- **Missing values:** none
- **Class balance:** imbalanced, so the classification report (precision, recall, F1) is used next to accuracy
- The dataset file `Dry_Bean_Dataset.xlsx` is included in the repository. If it is missing, the notebook downloads it automatically on the first run (internet connection needed).

## Project workflow

1. **Exploratory data analysis:** class distribution, correlation analysis (15 of 120 feature pairs have a correlation above 0.95, for example Area and ConvexArea) and class separation per feature
2. **Preprocessing:** duplicate rows are removed before the split, so the same bean cannot appear in both the training set and the test set. Then a stratified 70/15/15 train/validation/test split. Scaling is done by a Keras `Normalization` layer that is the first layer of the model and is adapted on the training set only, to avoid data leakage
3. **Baseline model:** a small 16-8 network used as the reference
4. **Topology comparison:** five network sizes trained and compared
5. **Regularization:** dropout, early stopping and model checkpointing (both watch the validation loss, and the best weights are reloaded from the checkpoint file after training)
6. **Model selection:** 5-fold stratified cross validation and grid search with SciKeras and scikit-learn
7. **Final evaluation:** one evaluation on the held-out test set
8. **Diagnostics:** learning curves, learning-curve vs. training-size study and error analysis
9. **Saving:** the final model is saved in the Keras format. The scaling is part of the saved model, so it accepts the raw measurements and no separate scaler file is needed
10. **Baseline comparison:** Logistic Regression and Random Forest trained on the same train/test split as the MLP

A fixed random seed (7) is used everywhere for reproducibility.

## Model

| Part | Choice |
|---|---|
| Input | 16 raw features, scaled by a `Normalization` layer inside the model |
| Hidden layers | Dense layers with ReLU (best CV setting: 32-16) |
| Output | Dense(7) with softmax |
| Loss | Sparse categorical cross entropy |
| Optimizer | Adam (best from grid search) |
| Batch size | 64 |
| Regularization | Early stopping and checkpointing, both on the validation loss; dropout was tested |

## Experiments

**Topologies (validation accuracy):** all five topologies gave a similar validation accuracy (between 92.9% and 94.1% at the best epoch). Bigger networks fit the training set better but did not improve validation accuracy, so a small network is enough for this data.

**Hidden activation functions:** ReLU, tanh and sigmoid were compared in the same 32-16 network. ReLU gave the best validation accuracy (93.80%), ahead of sigmoid (93.50%) and tanh (93.16%), so ReLU is kept in the final model.

**5-fold cross validation:**

| Network | CV accuracy |
|---|---|
| 16-8 | 92.32% |
| 32-16 | 92.74% |
| 64-32 with dropout | 92.77% |

**Grid search:** the best setting was Adam, no dropout, batch size 64 (about 92.8% CV accuracy).

**Comparison with classical models (same split, same seed; Logistic Regression and Random Forest use a `StandardScaler` fitted on the training set):**

| Model | Test accuracy | Macro F1 |
|---|---|---|
| MLP 32-16 (final model) | 93.01% | 0.943 |
| Logistic Regression | 92.86% | 0.941 |
| Random Forest | 92.62% | 0.938 |

The MLP is at least as good as the classical models, but the gap is small (3 to 8 beans out of 2,032) and within the normal variation of a single split, so it is not claimed to be clearly better.

**Early stopping:** training stopped after 94 epochs and the best epoch was 79.

**Training size:** each size was trained with 3 different seeds and the mean and spread were measured. Validation accuracy was about 92.3% with only 10% of the training data and about 93.5% with all of it, with a spread of at most 0.3 points between seeds, so adding more data of the same kind helps very little.

**Learning-rate schedule:** a constant learning rate was compared with a step decay schedule on the same network. The constant rate reached 93.80% (93.90% at its best epoch) and the decay reached 93.60% (93.65%), a difference of a fraction of a point, so the schedule is not worth the extra complexity for this data.

## Results

| Metric | Value |
|---|---|
| Test accuracy | **93.01%** |
| Macro F1-score | **0.943** |
| Errors on the test set | 142 of 2,032 (7.0%) |

- Bombay is classified perfectly.
- Sira is the hardest class (F1 0.878).
- At the best epoch the training accuracy (93.37%) and the validation accuracy (93.55%) are almost the same, so there is no real overfitting.

## Error analysis

- Most mistakes are between **Dermason** and **Sira**, two beans with very similar shapes (47 Dermason predicted as Sira, 15 Sira predicted as Dermason).
- The model is less confident when it is wrong: average confidence is about 0.71 for wrong predictions and 0.95 for correct ones. A confidence threshold could flag uncertain beans for manual checking.

## Limitations and future work

- Only shape features are used. Color and texture features could separate Dermason and Sira better.
- The dataset is imbalanced. Class weights or resampling could be tested.
- Only two classical baselines were tried with default-like settings. Tuned gradient boosting (for example XGBoost) was not compared.
- Cross validation and grid search used a small number of epochs to keep the run time reasonable.
- Results can differ slightly between machines even with a fixed seed.
- The web app takes measured features, not photos. Extracting the same 16 features from a phone photo was tried, but a photo has no scale reference and the model depends strongly on bean size, so the accuracy on photos was too low to rely on.

## Repository structure

```
.
├── dry-bean-nn-project.ipynb   # full notebook with outputs
├── Dry_Bean_Dataset.xlsx       # dataset (UCI Dry Bean)
├── dry_bean_mlp.keras          # saved final model
├── app.py                      # Streamlit app: table of features in, bean type out
├── sample_300.csv              # 300 real test rows to try in the app
├── .streamlit/
│   └── config.toml             # app colour theme
├── requirements.txt            # dependencies of the app
├── requirements-notebook.txt   # dependencies of the notebook
├── README.md
└── .gitignore
```

## How to run

```bash
git clone https://github.com/shrouk01033/DryBean.git
cd DryBean
pip install -r requirements-notebook.txt
jupyter notebook dry-bean-nn-project.ipynb
```

Run all cells from top to bottom. The notebook also writes `best_beans.weights.h5` (best checkpoint) and the final saved model while it runs.

## Web app

`app.py` is a Streamlit app that classifies beans with the saved model `dry_bean_mlp.keras`, used exactly as saved. Nothing is retrained. The model contains its own `Normalization` layer, so it takes the 16 raw feature values.

Upload a CSV or XLSX file with the 16 feature columns and every row gets a predicted bean type and a confidence. The column names must match the dataset exactly, including the dataset's own spelling `AspectRation`. The results can be downloaded as CSV.

If the file also has a `Class` column (the actual bean type), the app compares it with the predictions and shows:

- the overall accuracy, and the number of correct and wrong predictions
- the accuracy, actual count and predicted count of every class
- a confusion matrix (rows are the actual class, columns the predicted class)
- every row with its actual class, predicted class and a Correct or Wrong badge

`sample_300.csv` is a ready-made example: 300 rows drawn at random, stratified by class (seed 7), from the held-out test set of the notebook's split, so the model never trained on them. The model scores 92.33% on it (277 of 300), close to the 93.01% on the full test set.

The look is set in `app.py` (custom CSS) and in `.streamlit/config.toml` (colour theme). A sidebar summarises how the app works and its limits.

### Run it locally

`app.py` must sit in the repository root, next to `dry_bean_mlp.keras`, because the app loads the model by its relative path. The `.streamlit` folder must also be in the root so that the theme is applied.

```bash
pip install -r requirements.txt
streamlit run app.py
```

### Deploy it for free on Streamlit Community Cloud

1. Push `app.py`, `requirements.txt`, `.streamlit/config.toml` and `dry_bean_mlp.keras` to the `main` branch of the GitHub repository.
2. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
3. Click **Create app**, choose this repository, branch `main`, and set the main file path to `app.py`.
4. Open **Advanced settings** and choose Python 3.13. The model was saved with Keras 3.15, which needs Python 3.11 or newer.
5. Click **Deploy**. The first start takes a few minutes while TensorFlow installs. You get a public `.streamlit.app` link.

`requirements.txt` only lists what the app needs, so the cloud install stays small. The packages for the notebook (Jupyter, SciKeras, scikit-learn, Matplotlib) are in `requirements-notebook.txt`.

### Limits

- The app classifies measurements, not photos. The values must come from the same kind of images as the dataset (same camera set-up and pixel scale). Features measured from a phone photo would be on a different scale and would give wrong predictions.
- 93.01% is the accuracy on the held-out test set. If the uploaded file contains rows the model was trained on (for example the full dataset), the accuracy shown will be a little higher and is not a fair test.
- The confidence value is the model's softmax probability, not a measured accuracy.

## Tools

Python, TensorFlow / Keras (with a `Normalization` layer), scikit-learn, SciKeras, pandas, NumPy, Matplotlib, Streamlit (web app).

## Reference

Koklu, M. and Ozkan, I. A. (2020). Multiclass classification of dry beans using computer vision and machine learning techniques. *Computers and Electronics in Agriculture*, 174, 105507.
