# Lab 03: Computer Vision with Classical Machine Learning (Face Recognition)

**Notebook:** [Classical_ML_Face_Recognition.ipynb](Classical_ML_Face_Recognition.ipynb)

## Problem Statement

Identify which of 40 people appears in a face image, using only 10 photos per person. With so little data, the real challenge is building a model that generalizes to new photos instead of memorizing the training set.

## Approach

1. **Data split:** divided 400 images into training (240), validation (80), and test (80) sets with stratification, so every person appears in every split.
2. **Feature extraction:** converted raw pixels (4,096 values per image) into
   * **HOG** (Histogram of Oriented Gradients), which captures edge directions and face shape
   * **LBP** (Local Binary Patterns), which captures texture as a compact 10 value histogram
3. **Classifiers:** trained a Support Vector Machine (RBF kernel, with feature scaling) and a Random Forest on each feature type.
4. **Overfitting study:** compared an unconstrained 500 tree Random Forest against a depth limited model checked with 5 fold stratified cross validation.
5. **Model selection:** chose the final model using validation accuracy and the train versus validation gap.

## Results

| Model | Train Accuracy | Validation Accuracy | Overfitting Gap |
|---|---|---|---|
| **SVM + HOG** | 1.000 | **0.963** | **0.037** |
| SVM + LBP | 0.571 | 0.412 | 0.158 |
| Random Forest + HOG | 1.000 | 0.887 | 0.113 |
| Random Forest + LBP | 1.000 | 0.388 | 0.613 |

* **Selected model:** SVM + HOG, the only option with both the highest validation accuracy and the smallest gap.
* The unconstrained Random Forest scored 100% on training data and 92.5% on validation.
* The depth limited Random Forest averaged 77.9% (plus or minus 7.5%) in 5 fold cross validation and scored 75.0% on validation, which showed that limiting tree depth too much on 6 images per person can cause underfitting.

| HOG features | Overfitting check |
|---|---|
| ![HOG](results/hog_visualization.png) | ![Overfitting](results/overfitting_reality_check.png) |

All figures are saved in the [results](results/) folder.

## Key Findings

* HOG features were far more useful than LBP for telling faces apart, because face identity depends on shape and edge layout more than overall texture.
* Perfect training accuracy says nothing on its own; the gap between training and validation accuracy is what reveals memorization.
* The test set must stay untouched until the very end so the final evaluation is unbiased.

## Technologies Used

Python, scikit learn (SVC, RandomForestClassifier, StratifiedKFold, StandardScaler), scikit image (HOG, LBP), OpenCV, NumPy, Matplotlib, Seaborn

## Dataset

This project uses the **Olivetti Faces** dataset (400 grayscale 64 x 64 images of 40 people, from AT&T Laboratories Cambridge). It is not stored in this repository; it downloads automatically with sklearn.datasets.fetch_olivetti_faces(). More information: [scikit learn documentation](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.fetch_olivetti_faces.html).

## How to Run

Open the notebook in Google Colab and choose **Runtime, Run all**. Locally, install the libraries with pip install scikit-learn scikit-image opencv-python-headless matplotlib seaborn.
