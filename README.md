# Spaceship Titanic: ML Classification

Binary classification on the Kaggle [Spaceship Titanic](https://www.kaggle.com/competitions/spaceship-titanic) dataset: predict which passengers were transported to another dimension.

## Results

5-fold cross-validation, grouped by passenger group (`GroupKFold`), metric: accuracy.

| Model | CV accuracy |
|---|---|
| Baseline (most frequent class) | 0.5036 |
| Logistic Regression | 0.7905 ± 0.0071 |
| HistGradientBoosting | **0.8143 ± 0.0124** |

## Approach

- **Validation:** passengers from the same group (the part of `PassengerId` before `_`) are never split between train and validation folds, which avoids leakage.
- **Features:** `Group`, `GroupSize`, `Deck`, `CabinNum`, `Side` (from `Cabin`), `TotalSpend` (sum of the five spending columns).
- **Missing values:** about 2% per column; spending is set to 0 for passengers in cryosleep, other values are imputed inside the pipeline (median for numeric, mode for categorical).

## Ablation study

Dropping features from the full HistGradientBoosting model:

| Removed | CV accuracy | Change |
|---|---|---|
| nothing (full model) | 0.8143 | 0.0000 |
| GroupSize | 0.8127 | -0.0016 |
| Cabin features (Deck, Side, CabinNum) | 0.7922 | -0.0221 |
| TotalSpend | 0.8106 | -0.0037 |
| All spending columns | 0.7530 | -0.0613 |
| CryoSleep | 0.8129 | -0.0014 |
| Age | 0.8143 | 0.0000 |

Spending columns carry most of the signal, followed by cabin features. Differences below about 0.5 percentage points are within fold-to-fold noise (std 0.007–0.017).

## Run it

Download `train.csv` and `test.csv` from the competition page into a `data/` folder (data is not included in this repository), then open the notebook in `notebooks/` with Jupyter and run all cells.

Stack: Python, pandas, NumPy, scikit-learn.
