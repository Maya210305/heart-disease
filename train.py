"""Steps 2-7: explore, preprocess, EDA, train, evaluate, save the model.

Run:
    python train.py                      # uses data/heart.csv
    python train.py --data path/to.csv --out-dir some/dir
"""
import argparse
import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET = "HeartDisease"
NUMERIC = ["Age", "RestingBP", "Cholesterol", "FastingBS", "MaxHR", "Oldpeak"]
CATEGORICAL = ["Sex", "ChestPainType", "RestingECG", "ExerciseAngina", "ST_Slope"]
RANDOM_STATE = 42


# --------------------------------------------------------------------------
# Step 2: explore the dataset
# --------------------------------------------------------------------------
def explore(df: pd.DataFrame) -> None:
    print("=" * 70)
    print("STEP 2: DATASET EXPLORATION")
    print("=" * 70)
    print(f"Shape: {df.shape[0]} rows x {df.shape[1]} columns\n")
    print("Column types:")
    print(df.dtypes, "\n")
    print("First rows:")
    print(df.head(), "\n")
    print("Numeric summary:")
    print(df.describe().T, "\n")
    print("Missing values (NaN):")
    print(df.isna().sum(), "\n")
    print("Zero values in columns where 0 is physiologically impossible:")
    print(f"  Cholesterol == 0: {(df['Cholesterol'] == 0).sum()}")
    print(f"  RestingBP   == 0: {(df['RestingBP'] == 0).sum()}\n")
    print(f"Duplicate rows: {df.duplicated().sum()}\n")
    print(f"Target '{TARGET}' distribution:")
    print(df[TARGET].value_counts(normalize=True).round(3), "\n")


# --------------------------------------------------------------------------
# Step 3: cleaning (the encoding/scaling lives inside the sklearn Pipeline so
# the exact same transformations are applied in Flask at prediction time)
# --------------------------------------------------------------------------
def clean(df: pd.DataFrame) -> pd.DataFrame:
    print("=" * 70)
    print("STEP 3: DATA PREPROCESSING")
    print("=" * 70)
    df = df.copy()
    before = len(df)
    df = df.drop_duplicates()
    print(f"Removed {before - len(df)} duplicate rows")

    # 0 is not a valid cholesterol / resting BP -> it means "not recorded".
    for col in ["Cholesterol", "RestingBP"]:
        n = (df[col] == 0).sum()
        df.loc[df[col] == 0, col] = np.nan
        print(f"Converted {n} impossible zeros in {col} to NaN (imputed later)")
    return df


def build_preprocessor() -> ColumnTransformer:
    numeric_pipe = Pipeline(
        [("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]
    )
    categorical_pipe = Pipeline(
        [
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        [("num", numeric_pipe, NUMERIC), ("cat", categorical_pipe, CATEGORICAL)]
    )


# --------------------------------------------------------------------------
# Step 4: EDA
# --------------------------------------------------------------------------
def eda(df: pd.DataFrame, out: Path) -> None:
    print("=" * 70)
    print("STEP 4: EXPLORATORY DATA ANALYSIS")
    print("=" * 70)
    out.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    # 1. target balance
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.countplot(data=df, x=TARGET, ax=ax)
    ax.set_title("Target distribution (0 = healthy, 1 = heart disease)")
    fig.tight_layout()
    fig.savefig(out / "01_target_distribution.png", dpi=120)
    plt.close(fig)

    # 2. numeric distributions by target
    fig, axes = plt.subplots(2, 3, figsize=(14, 7))
    for ax, col in zip(axes.ravel(), NUMERIC):
        if df[col].nunique() <= 2:
            sns.countplot(data=df, x=col, hue=TARGET, ax=ax)
        else:
            sns.histplot(data=df, x=col, hue=TARGET, kde=True, ax=ax, element="step")
        ax.set_title(col)
    fig.suptitle("Numeric features by target")
    fig.tight_layout()
    fig.savefig(out / "02_numeric_distributions.png", dpi=120)
    plt.close(fig)

    # 3. categorical vs target (rate of heart disease)
    fig, axes = plt.subplots(2, 3, figsize=(14, 7))
    for ax, col in zip(axes.ravel(), CATEGORICAL):
        rate = df.groupby(col)[TARGET].mean().sort_values()
        sns.barplot(x=rate.index, y=rate.values, ax=ax)
        ax.set_ylabel("Heart disease rate")
        ax.set_title(col)
    axes.ravel()[-1].axis("off")
    fig.suptitle("Heart disease rate per category")
    fig.tight_layout()
    fig.savefig(out / "03_categorical_vs_target.png", dpi=120)
    plt.close(fig)

    # 4. boxplots (outliers)
    fig, axes = plt.subplots(1, 4, figsize=(15, 4))
    for ax, col in zip(axes, ["Age", "RestingBP", "Cholesterol", "MaxHR"]):
        sns.boxplot(data=df, x=TARGET, y=col, ax=ax)
        ax.set_title(col)
    fig.tight_layout()
    fig.savefig(out / "04_boxplots.png", dpi=120)
    plt.close(fig)

    # 5. correlation heatmap
    encoded = pd.get_dummies(df, columns=CATEGORICAL, drop_first=True).astype(float)
    fig, ax = plt.subplots(figsize=(11, 9))
    sns.heatmap(encoded.corr(), annot=True, fmt=".2f", cmap="coolwarm", ax=ax,
                annot_kws={"size": 7})
    ax.set_title("Correlation heatmap (categoricals one-hot encoded)")
    fig.tight_layout()
    fig.savefig(out / "05_correlation_heatmap.png", dpi=120)
    plt.close(fig)

    top = encoded.corr()[TARGET].drop(TARGET).sort_values(key=abs, ascending=False)
    print("Features most correlated with the target:")
    print(top.head(6).round(3), "\n")
    print(f"EDA plots saved to {out}\n")


# --------------------------------------------------------------------------
# Steps 5-6: train and evaluate
# --------------------------------------------------------------------------
def train_and_evaluate(df: pd.DataFrame, out: Path):
    print("=" * 70)
    print("STEP 5: MODEL TRAINING")
    print("=" * 70)
    X = df[NUMERIC + CATEGORICAL]
    y = df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )
    print(f"Train: {len(X_train)} rows | Test: {len(X_test)} rows\n")

    candidates = {
        "LogisticRegression": LogisticRegression(max_iter=1000),
        "RandomForest": RandomForestClassifier(n_estimators=300, random_state=RANDOM_STATE),
        "GradientBoosting": GradientBoostingClassifier(random_state=RANDOM_STATE),
    }
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    cv_scores = {}
    for name, clf in candidates.items():
        pipe = Pipeline([("prep", build_preprocessor()), ("model", clf)])
        scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc")
        cv_scores[name] = scores.mean()
        print(f"{name:20s} 5-fold CV ROC-AUC: {scores.mean():.4f} (+/- {scores.std():.4f})")

    best_name = max(cv_scores, key=cv_scores.get)
    print(f"\nSelected model: {best_name}\n")
    best = Pipeline([("prep", build_preprocessor()), ("model", candidates[best_name])])
    best.fit(X_train, y_train)

    print("=" * 70)
    print("STEP 6: MODEL EVALUATION (held-out test set)")
    print("=" * 70)
    pred = best.predict(X_test)
    proba = best.predict_proba(X_test)[:, 1]
    metrics = {
        "model": best_name,
        "accuracy": accuracy_score(y_test, pred),
        "precision": precision_score(y_test, pred),
        "recall": recall_score(y_test, pred),
        "f1": f1_score(y_test, pred),
        "roc_auc": roc_auc_score(y_test, proba),
    }
    for k, v in metrics.items():
        print(f"{k:10s}: {v:.4f}" if k != "model" else f"{k:10s}: {v}")
    print("\nClassification report:")
    print(classification_report(y_test, pred, target_names=["Healthy", "Heart disease"]))

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    ConfusionMatrixDisplay.from_predictions(y_test, pred, ax=axes[0], cmap="Blues")
    axes[0].set_title("Confusion matrix")
    RocCurveDisplay.from_predictions(y_test, proba, ax=axes[1])
    axes[1].set_title(f"ROC curve (AUC = {metrics['roc_auc']:.3f})")
    fig.tight_layout()
    fig.savefig(out / "06_evaluation.png", dpi=120)
    plt.close(fig)
    return best, metrics, X_train


# --------------------------------------------------------------------------
# Step 7: save
# --------------------------------------------------------------------------
def save(model, metrics, X_train, model_dir: Path) -> None:
    print("=" * 70)
    print("STEP 7: SAVING THE MODEL")
    print("=" * 70)
    model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_dir / "heart_model.joblib")

    # Typical values used to pre-fill the HTML form
    defaults = {c: float(X_train[c].median()) for c in NUMERIC}
    (model_dir / "metrics.json").write_text(
        json.dumps({**metrics, "form_defaults": defaults}, indent=2)
    )
    print(f"Saved {model_dir / 'heart_model.joblib'}")
    print(f"Saved {model_dir / 'metrics.json'}")


def main():
    base = Path(__file__).parent
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(base / "data" / "heart.csv"))
    ap.add_argument("--out-dir", default=str(base))
    args = ap.parse_args()
    out_dir = Path(args.out_dir)

    df = pd.read_csv(args.data)
    explore(df)
    df = clean(df)
    eda(df, out_dir / "eda_plots")
    model, metrics, X_train = train_and_evaluate(df, out_dir / "eda_plots")
    save(model, metrics, X_train, out_dir / "model")


if __name__ == "__main__":
    main()
