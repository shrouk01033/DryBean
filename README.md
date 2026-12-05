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
- The web app measures features from photos, which are not the images the model was trained on. It loses the bean's real size and expects a top-down photo, so its accuracy on photos is lower than 93.01% (see the web app section).

## Repository structure

```
.
├── dry-bean-nn-project.ipynb   # full notebook with outputs
├── Dry_Bean_Dataset.xlsx       # dataset (UCI Dry Bean)
├── dry_bean_mlp.keras          # saved final model
├── app.py                      # Streamlit app: photo or feature table in, bean type out
├── bean_features.py            # segmentation and the 16 features measured from a photo
├── validate_features.py        # checks the feature formulas against the dataset
├── make_test_image.py          # makes a synthetic bean photo for testing
├── requirements.txt            # Python dependencies
├── .streamlit/
│   └── config.toml             # app colour theme
├── README.md
└── .gitignore
```

## How to run

```bash
git clone https://github.com/shrouk01033/DryBean.git
cd DryBean
pip install -r requirements.txt
jupyter notebook dry-bean-nn-project.ipynb
```

Run all cells from top to bottom. The notebook also writes `best_beans.weights.h5` (best checkpoint) and the final saved model while it runs.

## Web app

`app.py` is a Streamlit app that classifies a bean with the saved model `dry_bean_mlp.keras`, used exactly as saved. Nothing is retrained. The model contains its own `Normalization` layer, so it takes the 16 raw feature values.

It has two tabs:

- **Bean photo:** upload a photo of one bean. The app separates the bean from the background, measures the same 16 features as the dataset, and shows the predicted type with a confidence bar, the top 3 types with their probabilities, the segmented bean, and a table of the 16 extracted values next to the minimum, mean and maximum of each feature in the training data. Each value gets an "In range" or "Outside range" badge, and the app warns when a feature is outside what the model was trained on.
- **Feature table:** upload a CSV or XLSX that already has the 16 feature columns. Every row gets a prediction and a confidence, and the result can be downloaded as CSV. The column names must match the dataset exactly, including the dataset's own spelling `AspectRation`.

The look is set in `app.py` (custom CSS) and in `.streamlit/config.toml` (colour theme). A sidebar summarises how the app works and its limits.

### Run it locally

`app.py` and `bean_features.py` must sit in the repository root, next to `dry_bean_mlp.keras` and `Dry_Bean_Dataset.xlsx`, because the app loads both files by their relative path. The `.streamlit` folder must also be in the root so that the theme is applied.

```bash
pip install -r requirements.txt
streamlit run app.py
```

### Deploy it for free on Streamlit Community Cloud

1. Push `app.py`, `bean_features.py`, `requirements.txt`, `.streamlit/config.toml`, `dry_bean_mlp.keras` and `Dry_Bean_Dataset.xlsx` to the `main` branch of the GitHub repository.
2. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
3. Click **Create app**, choose this repository, branch `main`, and set the main file path to `app.py`.
4. Open **Advanced settings** and choose Python 3.13. The model was saved with Keras 3.15, which needs Python 3.11 or newer.
5. Click **Deploy**. The first start takes a few minutes while TensorFlow installs. You get a public `.streamlit.app` link.

The app itself only needs `streamlit`, `tensorflow-cpu`, `keras`, `numpy`, `pandas`, `openpyxl`, `opencv-python-headless` and `pillow`. The notebook packages in `requirements.txt` (Jupyter, SciKeras, scikit-learn, Matplotlib) make the cloud install slower, so a deployment can use a shorter requirements file with only those packages.

### How the features are measured from a photo

1. **Segmentation** (`segment_bean`): the background colour is the median colour of a thin frame around the photo. Every pixel is scored by its distance from that colour, where colour counts much more than lightness, so a soft shadow on white paper is ignored and a pale bean is still found. Otsu thresholding splits bean from background, small specks are removed, a larger closing step joins pale highlights to the bean, and only the largest contour is kept and filled.
2. **Calibration** (`calibrate_mask`): Area, Perimeter, the axis lengths and ConvexArea are in pixels, so they depend on the camera distance and resolution. The mask is resized so that its Area equals the dataset's median Area (44,580 pixels) before anything is measured. Without this, a normal phone photo gives values far outside the training range and the prediction is meaningless. The shape ratios do not change when the mask is resized.
3. **Measurement** (`compute_features`): the 16 features below, computed from the calibrated mask. The outline of a pixel mask is a staircase, so the outline points are averaged with their neighbours before the Perimeter is measured. Without this the Perimeter is about 5% too long and roundness about 0.09 too low. On filled ellipses the smoothed Perimeter is within about 0.2% of the true value.

With A the Area, P the Perimeter, L the MajorAxisLength and l the MinorAxisLength:

| Feature | Formula | Meaning |
|---|---|---|
| Area | number of pixels inside the bean | size |
| Perimeter | length of the bean outline (smoothed first, see step 3) | outline length |
| MajorAxisLength | `4 * sqrt(largest eigenvalue of the pixel covariance)` | long axis of the ellipse with the same second moments as the bean |
| MinorAxisLength | `4 * sqrt(smallest eigenvalue of the pixel covariance)` | short axis of that ellipse |
| AspectRation | L / l | how elongated the bean is |
| Eccentricity | sqrt(1 - (l / L)^2) | 0 for a circle, close to 1 for a long bean |
| ConvexArea | number of pixels in the convex hull | area of the smallest convex shape around the bean |
| EquivDiameter | sqrt(4 * A / pi) | diameter of a circle with the same area |
| Extent | A / (width * height of the bounding box) | how much of the bounding box the bean fills |
| Solidity | A / ConvexArea | how convex the bean is |
| roundness | 4 * pi * A / P^2 | 1 for a perfect circle |
| Compactness | EquivDiameter / L | how close the bean is to a circle |
| ShapeFactor1 | L / A | |
| ShapeFactor2 | A / L^3 | |
| ShapeFactor3 | A / ((L / 2)^2 * pi) | area compared with a circle of diameter L |
| ShapeFactor4 | A / ((L / 2) * (l / 2) * pi) | area compared with the ellipse of axes L and l |

Two details were checked against `Dry_Bean_Dataset.xlsx` instead of copied from the paper's text. Every formula above reproduces its dataset column (maximum relative error about 1e-15, see `validate_features.py`), and this check showed that the dataset's ShapeFactor2 is `A / L^3`, not `l / A`. The dataset's fifth column is spelled `AspectRation`, so the app uses that spelling.

### Validation

`python validate_features.py` checks the formulas against the dataset, shows that the calibration target equals the dataset's median Area, and compares the features extracted from a test photo with the minimum, mean and maximum of each feature in the dataset. The same synthetic bean photographed at 600, 1200 and 3000 pixels gives the same calibrated features, and all 16 fall inside the dataset range. Without calibration, the 600 and 3000 pixel versions put 8 of the 16 features outside the range. The app also marks every extracted feature as inside or outside the dataset range, and warns when one is outside.

### Accuracy caveat

The 93.01% test accuracy is measured on the dataset's own features, taken from images in a fixed set-up. A phone photo is not one of those images, so expect lower accuracy. These limits are built in:

- A photo has no ruler, so the bean is resized to the dataset's median size. Size is one of the strongest differences between classes (for example Bombay beans are much larger than Dermason beans), and it is lost. As a test, the model was run on the dataset's own rows after rescaling each bean to the median Area: accuracy dropped from about 93% to 48.1%. Horoz, Seker and Sira stay above 95%, but Barbunya (16%), Bombay, Cali and Dermason (0% each) are almost never found. The photo mode can therefore only tell apart beans that differ in shape, and is mostly reliable for Horoz, Seker and Sira.
- Photos taken from above work best. An angled photo shows the bean in perspective, which changes its outline and its measured shape.
- Segmentation assumes one bean on a plain, evenly lit background. Strong shadows, patterned surfaces or a bean with a colour close to the background give wrong outlines.

The confidence value is the model's softmax probability, not a measured accuracy.

## Tools

Python, TensorFlow / Keras (with a `Normalization` layer), scikit-learn, SciKeras, pandas, NumPy, Matplotlib, OpenCV and Streamlit (web app).

## Reference

Koklu, M. and Ozkan, I. A. (2020). Multiclass classification of dry beans using computer vision and machine learning techniques. *Computers and Electronics in Agriculture*, 174, 105507.
