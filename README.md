# Adult Income Classification: 5 ML Models Compared

## 1. Problem Statement
Predict whether a person earns **more than $50K per year** from census attributes (age, education, occupation, marital status, hours worked and so on). This is a **binary classification** problem. Five models (Logistic Regression, Decision Tree, K-Nearest Neighbors, Gaussian Naive Bayes and Random Forest) are trained on the same preprocessed data and compared using Accuracy, AUC, Precision, Recall, F1 and MCC. The positive class is `>50K`.

## 2. Dataset Description  [1 mark]
- **Source:** UCI Machine Learning Repository, *Adult* (Census Income) dataset, https://archive.ics.uci.edu/dataset/2/adult (Becker & Kohavi, 1996).
- **Why this dataset:** it meets the assignment conditions (at least 12 features, at least 1,000 instances) and contains the data problems that preprocessing is meant to solve: real missing values, duplicate rows, a mix of numeric and categorical features, and an imbalanced target.
- **Size:** 48,842 rows and 15 columns (14 features and 1 target). After removing 52 duplicate rows, 48,790 rows remain.
- **Target variable:** `income` (`<=50K` or `>50K`).
- **Features (14):**
  - *Numeric (6):* age, fnlwgt, education-num, capital-gain, capital-loss, hours-per-week.
  - *Categorical (8):* workclass, education, marital-status, occupation, relationship, race, sex, native-country.
- **Missing values:** coded as `?` in `workclass` (2,799), `occupation` (2,809) and `native-country` (857). In total 3,620 rows (about 7.4%) have at least one missing value.
- **Class distribution:** `<=50K` 37,109 (76.06%) and `>50K` 11,681 (23.94%) after de-duplication. The target is imbalanced, roughly 3 : 1 (see `outputs/class_and_missing.png`). A model that always predicts `<=50K` would already reach about 76% accuracy, so accuracy alone is not a good yardstick here.

## 3. GitHub Repository Link  [2 marks]
`https://github.com/RaviCBits/Adult-Income-Classification`

```
adult-income-classification/
├── requirements.txt
├── README.md
├── test_data.csv                    # the 20% hold-out test set (9,758 rows)
├── data/adult.csv                   # source data
├── model/
│   ├── classification_models.py     # full pipeline (script)
│   ├── classification_models.ipynb  # same pipeline (notebook)
│   └── *.joblib                     # saved trained models (5 files)
└── outputs/                         # results.csv + charts
```

### How to run
```bash
pip install -r requirements.txt
python model/classification_models.py        # or open and run model/classification_models.ipynb
```
Running either file re-creates the saved models, `test_data.csv`, `outputs/results.csv` and the charts. It takes about 10 seconds.

## 4. Preprocessing
| Step | What was done |
|---|---|
| Missing values | `?` converted to `NaN`. Found in 3 columns (3,620 rows). Handled by **imputation** (most frequent value for categorical columns, median for numeric columns) instead of dropping the rows, which would have discarded about 7% of the data. |
| Duplicates | **52** duplicate rows found and removed *before* the split, so identical rows cannot appear in both train and test. |
| Encoding | The 8 categorical features are **one-hot encoded** (`handle_unknown="ignore"`). The target is label-encoded (`<=50K` → 0, `>50K` → 1). |
| Scaling | `StandardScaler` on the numeric features for Logistic Regression and KNN (scale-sensitive). Decision Tree and Random Forest do not need it, and Naive Bayes was left unscaled. |
| Class imbalance | Examined (76 : 24). The split is stratified so train and test keep the same ratio (23.9% positive in both). No resampling was used; the models are judged with AUC, F1 and MCC as well as accuracy. |
| Split | 80:20 `train_test_split`, **stratified** on the target, `random_state=2025` (39,032 train / 9,758 test). |
| Leakage control | Imputation, encoding and scaling live inside an sklearn `Pipeline`, so they are fitted on training data only and merely applied to the test data. |

## 5. Models Used  [5 marks]
Model configurations (all use `random_state=2025` where applicable):

- **Logistic Regression:** `C=1.0`, `max_iter=2000`, standardized numeric inputs.
- **Decision Tree:** `max_depth=8`, `min_samples_leaf=20`.
- **K-Nearest Neighbors:** `k=25`, distance-weighted, standardized numeric inputs.
- **Naive Bayes:** Gaussian.
- **Random Forest:** 200 trees, `max_depth=16`, `min_samples_leaf=3`.

Metrics are computed on the 9,758-row test set. Precision, Recall and F1 are for the positive class (`>50K`). AUC is computed from the predicted probability of `>50K`.

### Comparison table
| ML Model Name | Accuracy | AUC | Precision | Recall | F1 | MCC |
|:--|--:|--:|--:|--:|--:|--:|
| Logistic Regression | 0.8458 | 0.8966 | 0.7161 | 0.5895 | 0.6466 | 0.5534 |
| Decision Tree | 0.8531 | 0.8991 | 0.7535 | 0.5745 | 0.6519 | 0.5693 |
| kNN | 0.8415 | 0.8870 | 0.6933 | **0.6057** | 0.6466 | 0.5470 |
| Naive Bayes | 0.7950 | 0.8260 | 0.6511 | 0.3099 | 0.4200 | 0.3460 |
| Random Forest (Ensemble) | **0.8613** | **0.9097** | **0.7804** | 0.5856 | **0.6691** | **0.5933** |

### Graphical representation  [2 marks]
![Class distribution and missing values](outputs/class_and_missing.png)

![Metrics comparison](outputs/metrics_comparison.png)

![Confusion matrices](outputs/confusion_matrices.png)

### Observations  [3 marks]
| ML Model Name | Observation about model performance |
|---|---|
| Logistic Regression | A strong, simple baseline: accuracy 0.846 and AUC 0.897, only slightly behind the tree models. It finds 59% of high earners with 72% precision. Its linear boundary cannot capture interactions such as education combined with hours worked. |
| Decision Tree | Accuracy 0.853 and AUC 0.899, close to Random Forest, with the second-best MCC (0.569). Limiting depth to 8 and leaf size to 20 prevents overfitting. It is also the easiest model to explain. |
| kNN | Accuracy 0.842 and AUC 0.887, the best **recall** (0.606) but the lowest precision among the stronger models (0.693), so it flags more high earners but also more false alarms (626 false positives). With about 100 one-hot columns, distances become less informative, which limits KNN. It is also the slowest model at prediction time. |
| Naive Bayes | The weakest model: accuracy 0.795 (barely above the 76% majority-class baseline), AUC 0.826 and recall only 0.31, so it misses about 69% of high earners. The Gaussian assumption fits badly with one-hot (binary) columns and heavily skewed features such as capital-gain, and the features are strongly correlated (education and education-num, marital-status and relationship). |
| Random Forest (Ensemble) | **Best on accuracy (0.861), AUC (0.910), precision (0.780), F1 (0.669) and MCC (0.593).** Averaging 200 decorrelated trees reduces the variance of a single tree and captures non-linear interactions, with the fewest false positives (385). |
| **Overall Winner for your dataset?** | **Random Forest (Ensemble).** It is best on accuracy (0.861), AUC (0.910), precision (0.780), F1 (0.669) and MCC (0.593), followed by Decision Tree and Logistic Regression. Because of the 76 : 24 imbalance, accuracy is flattering: every model misses roughly 39% or more of the `>50K` group (recall 0.31 to 0.61), so accuracy has to be read together with F1, MCC and AUC. Possible improvements are class weights or resampling (SMOTE), threshold tuning, and gradient boosting. |

*Note: `sex` and `race` are in the dataset as provided and are used here only for the academic comparison of the algorithms.*

## 6. Screenshot of Execution on BITS Virtual Lab  [2 marks]
`<INSERT YOUR BITS VIRTUAL LAB SCREENSHOT HERE>`
