"""
UCI Adult Income - binary classification with 5 models.
Predict whether a person earns >50K per year.

Run from the project root:   python model/classification_models.py
"""
import os
import warnings
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, roc_auc_score, precision_score,
                             recall_score, f1_score, matthews_corrcoef,
                             confusion_matrix)

warnings.filterwarnings("ignore")
SEED = 2025
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data", "adult.csv")
OUT = os.path.join(ROOT, "outputs")
MODEL_DIR = os.path.join(ROOT, "model")
os.makedirs(OUT, exist_ok=True)

# ------------------------------------------------------------------ Step 1
df = pd.read_csv(DATA, skipinitialspace=True)
df = df.replace("?", np.nan)                       # missing values are coded '?'
TARGET = "income"
print("Shape:", df.shape)
print("\nFeature types:\n", df.dtypes)

# ------------------------------------------------------------------ Step 2
miss = df.isna().sum()
miss = miss[miss > 0]
print("\nMissing values per column:\n", miss)
print("Rows with at least one missing value:", int(df.isna().any(axis=1).sum()))

n_dup = int(df.duplicated().sum())
print("Duplicate rows:", n_dup)
df = df.drop_duplicates().reset_index(drop=True)   # drop BEFORE split: no leakage
print("Shape after de-duplication:", df.shape)

# class imbalance examination
counts = df[TARGET].value_counts()
print("\nClass distribution:\n", counts, "\n", (counts / len(df) * 100).round(2).astype(str) + " %")

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
sns.countplot(x=TARGET, data=df, color="#4C78A8", ax=ax[0])
ax[0].set_title("Class distribution (target: income)")
miss.sort_values().plot(kind="barh", color="#E45756", ax=ax[1])
ax[1].set_title("Missing values per column")
plt.tight_layout(); plt.savefig(os.path.join(OUT, "class_and_missing.png"), dpi=150); plt.close()

X = df.drop(columns=[TARGET])
le = LabelEncoder()                                # '<=50K' -> 0, '>50K' -> 1
y = le.fit_transform(df[TARGET])
print("Target encoding:", dict(zip(le.classes_, le.transform(le.classes_))))

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=SEED)   # 80:20, stratified
print("\nTrain:", X_train.shape, " Test:", X_test.shape)
print("Positive-class share  train: %.3f  test: %.3f" % (y_train.mean(), y_test.mean()))

num_cols = X.select_dtypes(include="number").columns.tolist()
cat_cols = [c for c in X.columns if c not in num_cols]
print("Numeric features:", num_cols)
print("Categorical features:", cat_cols)

def make_pre(scale):
    """Imputation + encoding + (optional) scaling. Fitted on training data only,
    because it lives inside the Pipeline that is fitted on X_train."""
    num = [("imp", SimpleImputer(strategy="median"))]
    if scale:
        num.append(("scale", StandardScaler()))
    cat = [("imp", SimpleImputer(strategy="most_frequent")),
           ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]
    return ColumnTransformer([("num", Pipeline(num), num_cols),
                              ("cat", Pipeline(cat), cat_cols)])

# ------------------------------------------------------------------ Step 3
models = {
    "Logistic Regression": Pipeline([("pre", make_pre(True)),
        ("clf", LogisticRegression(max_iter=2000, C=1.0, random_state=SEED))]),
    "Decision Tree": Pipeline([("pre", make_pre(False)),
        ("clf", DecisionTreeClassifier(max_depth=8, min_samples_leaf=20, random_state=SEED))]),
    "K-Nearest Neighbors": Pipeline([("pre", make_pre(True)),
        ("clf", KNeighborsClassifier(n_neighbors=25, weights="distance", n_jobs=-1))]),
    "Naive Bayes (Gaussian)": Pipeline([("pre", make_pre(False)),
        ("clf", GaussianNB())]),
    "Random Forest": Pipeline([("pre", make_pre(False)),
        ("clf", RandomForestClassifier(n_estimators=200, max_depth=16,
                                       min_samples_leaf=3, random_state=SEED, n_jobs=-1))]),
}

rows, cms = [], {}
for name, pipe in models.items():
    pipe.fit(X_train, y_train)
    pred = pipe.predict(X_test)
    proba = pipe.predict_proba(X_test)[:, 1]
    rows.append({
        "Model": name,
        "Accuracy": accuracy_score(y_test, pred),
        "AUC": roc_auc_score(y_test, proba),
        "Precision": precision_score(y_test, pred, zero_division=0),
        "Recall": recall_score(y_test, pred, zero_division=0),
        "F1": f1_score(y_test, pred, zero_division=0),
        "MCC": matthews_corrcoef(y_test, pred),
    })
    cms[name] = confusion_matrix(y_test, pred)
    fname = name.lower().replace(" ", "_").replace("(", "").replace(")", "") + ".joblib"
    joblib.dump(pipe, os.path.join(MODEL_DIR, fname), compress=3)
    print("trained:", name)

res = pd.DataFrame(rows).set_index("Model").round(4)
res.to_csv(os.path.join(OUT, "results.csv"))
print("\n", res.to_string())

# test data (original labels, original missing values) for the repo
test_out = X_test.copy(); test_out[TARGET] = le.inverse_transform(y_test)
test_out.to_csv(os.path.join(ROOT, "test_data.csv"), index=False)

# ------------------------------------------------------------------ Graphs
ax = res.plot(kind="bar", figsize=(11, 5), width=0.8, colormap="tab10")
ax.set_title("Model comparison on the held-out test set"); ax.set_ylabel("Score")
ax.set_ylim(0, 1); ax.set_xlabel(""); plt.xticks(rotation=20, ha="right")
plt.legend(ncol=6, loc="upper center", bbox_to_anchor=(0.5, -0.2))
plt.tight_layout(); plt.savefig(os.path.join(OUT, "metrics_comparison.png"), dpi=150); plt.close()

fig, axes = plt.subplots(2, 3, figsize=(14, 8)); axes = axes.ravel()
for a, (name, cm) in zip(axes, cms.items()):
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=a,
                xticklabels=list(le.classes_), yticklabels=list(le.classes_))
    a.set_title(name, fontsize=11); a.set_xlabel("Predicted"); a.set_ylabel("Actual")
axes[-1].axis("off")
plt.tight_layout(); plt.savefig(os.path.join(OUT, "confusion_matrices.png"), dpi=150); plt.close()
print("\nDone. Outputs saved in", OUT)
