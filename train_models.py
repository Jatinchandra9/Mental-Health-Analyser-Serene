"""
Train leak-free Classification, Regression, and Random Forest models on:
1. DASS-42 (OpenPsychometrics, ~39k real respondents) — Depression, Anxiety, Stress scores & stages
2. DepSeverity (Reddit, 3,553 expert-annotated posts) — Free-text depression severity stages

Saves trained models via joblib and evaluation metrics to models/metrics.json.
"""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

DASS_PATH = DATA_DIR / "DASS_data_21.02.19" / "data.csv"
TEXT_PATH = DATA_DIR / "Reddit_depression_dataset.csv"

# Official UNSW DASS-42 subscale item mappings (1-indexed)
D_ALL = [3, 5, 10, 13, 16, 17, 21, 24, 26, 31, 34, 37, 38, 42]
A_ALL = [2, 4, 7, 9, 15, 19, 20, 23, 25, 28, 30, 36, 40, 41]
S_ALL = [1, 6, 8, 11, 12, 14, 18, 22, 27, 29, 32, 33, 35, 39]

# Official DASS-21 subset (used as input features in our check-in)
D_21 = [3, 5, 10, 13, 16, 17, 21]
A_21 = [2, 4, 7, 9, 15, 19, 20]
S_21 = [1, 6, 8, 11, 12, 14, 18]
DASS_21_ITEMS = D_21 + A_21 + S_21

# Held-out half (used as LEAK-FREE target: scaled x2 to match 0-42 clinical scale)
D_REST = [i for i in D_ALL if i not in D_21]
A_REST = [i for i in A_ALL if i not in A_21]
S_REST = [i for i in S_ALL if i not in S_21]

# Official UNSW severity cutoffs (on 0-42 scale)
STAGE_ORDER = ["Normal", "Mild", "Moderate", "Severe", "Extremely Severe"]
CUTOFFS = {
    "depression": [(9, "Normal"), (13, "Mild"), (20, "Moderate"), (27, "Severe"), (99, "Extremely Severe")],
    "anxiety": [(7, "Normal"), (9, "Mild"), (14, "Moderate"), (19, "Severe"), (99, "Extremely Severe")],
    "stress": [(14, "Normal"), (18, "Mild"), (25, "Moderate"), (33, "Severe"), (99, "Extremely Severe")],
}

TEXT_STAGES = ["minimum", "mild", "moderate", "severe"]

ITEM_TEXTS = {
    1: "I found myself getting upset by quite trivial things.",
    2: "I was aware of dryness of my mouth.",
    3: "I couldn't seem to experience any positive feeling at all.",
    4: "I experienced breathing difficulty without physical exertion.",
    5: "I just couldn't seem to get going.",
    6: "I tended to over-react to situations.",
    7: "I had a feeling of shakiness (e.g., legs going to give way).",
    8: "I found it difficult to relax.",
    9: "I found myself in situations that made me so anxious I was relieved when they ended.",
    10: "I felt that I had nothing to look forward to.",
    11: "I found myself getting upset rather easily.",
    12: "I felt that I was using a lot of nervous energy.",
    13: "I felt sad and depressed.",
    14: "I found myself getting impatient when I was delayed in any way.",
    15: "I had a feeling of faintness.",
    16: "I felt that I had lost interest in just about everything.",
    17: "I felt I wasn't worth much as a person.",
    18: "I felt that I was rather touchy.",
    19: "I perspired noticeably in the absence of high temperatures or exertion.",
    20: "I felt scared without any good reason.",
    21: "I felt that life wasn't worthwhile.",
}


def score_to_stage(score: float, scale: str) -> str:
    for upper, label in CUTOFFS[scale]:
        if score <= upper:
            return label
    return "Extremely Severe"


def clean_text(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"r/\w+", " ", text)
    text = re.sub(r"[^a-z0-9'\s.,!?]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def load_and_clean_dass() -> tuple[pd.DataFrame, dict]:
    print("Loading DASS-42 dataset...")
    df = pd.read_csv(DASS_PATH, sep="\t", low_memory=False)
    raw_rows = len(df)

    # Validity check: remove respondents who claimed to know fake words (VCL6, VCL9, VCL12)
    valid_mask = (df["VCL6"] == 0) & (df["VCL9"] == 0) & (df["VCL12"] == 0)
    # Sensible age range
    valid_mask &= (df["age"] >= 13) & (df["age"] <= 100)
    df = df.loc[valid_mask].copy()

    # Convert Q1A..Q42A from 1..4 to official 0..3 scoring
    q_cols = [f"Q{i}A" for i in range(1, 43)]
    for col in q_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce") - 1
    df = df.dropna(subset=q_cols).copy()
    for col in q_cols:
        df[col] = df[col].clip(0, 3).astype(int)

    # Full 42-item official scores (0-42) — for dataset exploration & summary stats
    df["depression_full"] = df[[f"Q{i}A" for i in D_ALL]].sum(axis=1)
    df["anxiety_full"] = df[[f"Q{i}A" for i in A_ALL]].sum(axis=1)
    df["stress_full"] = df[[f"Q{i}A" for i in S_ALL]].sum(axis=1)

    # Held-out half targets (items 22-42 ONLY, scaled x2 to 0-42) — ZERO direct leakage from DASS-21 inputs!
    df["depression_rest_x2"] = df[[f"Q{i}A" for i in D_REST]].sum(axis=1) * 2
    df["anxiety_rest_x2"] = df[[f"Q{i}A" for i in A_REST]].sum(axis=1) * 2
    df["stress_rest_x2"] = df[[f"Q{i}A" for i in S_REST]].sum(axis=1) * 2

    for scale in ["depression", "anxiety", "stress"]:
        df[f"{scale}_stage_full"] = df[f"{scale}_full"].apply(lambda s: score_to_stage(s, scale))
        df[f"{scale}_stage_rest"] = df[f"{scale}_rest_x2"].apply(lambda s: score_to_stage(s, scale))

    summary = {
        "name": "DASS-42 (OpenPsychometrics, 2017–2019)",
        "raw_rows": int(raw_rows),
        "cleaned_rows": int(len(df)),
        "removed_invalid": int(raw_rows - len(df)),
        "cleaning_rules": "Removed respondents failing fake-word validity check (VCL6/VCL9/VCL12) or with age outside 13–100; shifted Q1A–Q42A from 1–4 to official 0–3 scale.",
        "age_mean": round(float(df["age"].mean()), 1),
        "age_median": int(df["age"].median()),
        "stage_distributions": {
            scale: {
                stage: int((df[f"{scale}_stage_full"] == stage).sum())
                for stage in STAGE_ORDER
            }
            for scale in ["depression", "anxiety", "stress"]
        },
        "mean_scores": {
            scale: round(float(df[f"{scale}_full"].mean()), 2)
            for scale in ["depression", "anxiety", "stress"]
        },
    }
    print(f"  Cleaned DASS-42: {len(df):,} / {raw_rows:,} valid respondents.")
    return df, summary


def train_dass_models(df: pd.DataFrame) -> dict:
    feature_cols = [f"Q{i}A" for i in DASS_21_ITEMS]
    X = df[feature_cols].values

    results = {}
    bundle = {
        "feature_cols": feature_cols,
        "dass21_items": DASS_21_ITEMS,
        "item_texts": ITEM_TEXTS,
        "subscale_items_21": {"depression": D_21, "anxiety": A_21, "stress": S_21},
        "stage_order": STAGE_ORDER,
        "cutoffs": CUTOFFS,
        "classifiers": {},
        "regressors": {},
        "linear_regressors": {},
        "logistic_classifiers": {},
    }

    for scale in ["depression", "anxiety", "stress"]:
        print(f"\nTraining DASS-21 -> Unseen Half (22–42) models for {scale.upper()}...")
        y_reg = df[f"{scale}_rest_x2"].values
        y_cls = df[f"{scale}_stage_rest"].values

        X_train, X_test, y_reg_tr, y_reg_te, y_cls_tr, y_cls_te = train_test_split(
            X, y_reg, y_cls, test_size=0.2, random_state=42, stratify=y_cls
        )

        # --- REGRESSION ---
        reg_models = {
            "Linear Regression": LinearRegression(),
            "Ridge Regression": Ridge(alpha=10.0, random_state=42),
            "Random Forest Regressor": RandomForestRegressor(
                n_estimators=100,
                max_depth=16,
                min_samples_leaf=5,
                random_state=42,
                n_jobs=-1,
            ),
        }
        reg_metrics = {}
        for name, model in reg_models.items():
            t0 = time.time()
            model.fit(X_train, y_reg_tr)
            preds = np.clip(model.predict(X_test), 0, 42)
            mae = mean_absolute_error(y_reg_te, preds)
            rmse = float(np.sqrt(mean_squared_error(y_reg_te, preds)))
            r2 = r2_score(y_reg_te, preds)
            reg_metrics[name] = {
                "mae": round(float(mae), 3),
                "rmse": round(rmse, 3),
                "r2": round(float(r2), 4),
                "train_sec": round(time.time() - t0, 2),
            }
            print(f"  [Reg] {name:24s} -> MAE={mae:.3f}, RMSE={rmse:.3f}, R2={r2:.4f}")

        # --- CLASSIFICATION (balanced class weights to improve minority-stage recall) ---
        cls_models = {
            "Logistic Regression": Pipeline([
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=500, class_weight="balanced", random_state=42)),
            ]),
            "Decision Tree": DecisionTreeClassifier(
                max_depth=12, min_samples_leaf=10, class_weight="balanced", random_state=42
            ),
            "Random Forest Classifier": RandomForestClassifier(
                n_estimators=100,
                max_depth=16,
                min_samples_leaf=5,
                class_weight="balanced",
                random_state=42,
                n_jobs=-1,
            ),
        }
        cls_metrics = {}
        confusion_matrices = {}
        for name, model in cls_models.items():
            t0 = time.time()
            model.fit(X_train, y_cls_tr)
            preds = model.predict(X_test)
            acc = accuracy_score(y_cls_te, preds)
            f1_w = f1_score(y_cls_te, preds, average="weighted")
            f1_m = f1_score(y_cls_te, preds, average="macro")
            cls_metrics[name] = {
                "accuracy": round(float(acc), 4),
                "f1_weighted": round(float(f1_w), 4),
                "f1_macro": round(float(f1_m), 4),
                "train_sec": round(time.time() - t0, 2),
            }
            confusion_matrices[name] = confusion_matrix(
                y_cls_te, preds, labels=STAGE_ORDER
            ).tolist()
            print(f"  [Cls] {name:24s} -> Acc={acc:.4f}, F1_w={f1_w:.4f}, F1_m={f1_m:.4f}")

        # Feature importances from Random Forest Classifier
        rf_clf = cls_models["Random Forest Classifier"]
        importances = rf_clf.feature_importances_
        top_idx = np.argsort(importances)[::-1][:10]
        top_features = [
            {
                "item": feature_cols[i],
                "question_num": int(feature_cols[i][1:-1]),
                "text": ITEM_TEXTS[int(feature_cols[i][1:-1])],
                "importance": round(float(importances[i]), 4),
            }
            for i in top_idx
        ]

        bundle["regressors"][scale] = reg_models["Random Forest Regressor"]
        bundle["linear_regressors"][scale] = reg_models["Ridge Regression"]
        bundle["classifiers"][scale] = cls_models["Random Forest Classifier"]
        bundle["logistic_classifiers"][scale] = cls_models["Logistic Regression"]

        results[scale] = {
            "n_train": int(len(X_train)),
            "n_test": int(len(X_test)),
            "regression": reg_metrics,
            "classification": cls_metrics,
            "confusion_matrix_rf": confusion_matrices["Random Forest Classifier"],
            "confusion_matrix_lr": confusion_matrices["Logistic Regression"],
            "stage_order": STAGE_ORDER,
            "top_features": top_features,
        }

    # Bonus benchmark: Personality (TIPI) + Demographics ONLY (to prove how predictive traits are without DASS items)
    tipi_cols = [f"TIPI{i}" for i in range(1, 11)] + ["age", "gender", "education", "urban", "married"]
    tipi_df = df.dropna(subset=tipi_cols).copy()
    tipi_df = tipi_df[(tipi_df["TIPI1"] >= 1) & (tipi_df["TIPI1"] <= 7)]
    X_tipi = tipi_df[tipi_cols].values
    y_tipi = tipi_df["depression_full"].values
    Xt_tr, Xt_te, yt_tr, yt_te = train_test_split(X_tipi, y_tipi, test_size=0.2, random_state=42)
    rf_tipi = RandomForestRegressor(n_estimators=60, max_depth=12, min_samples_leaf=10, random_state=42, n_jobs=-1)
    rf_tipi.fit(Xt_tr, yt_tr)
    p_tipi = rf_tipi.predict(Xt_te)
    results["tipi_demographics_benchmark"] = {
        "features": tipi_cols,
        "target": "depression_full (0–42)",
        "mae": round(float(mean_absolute_error(yt_te, p_tipi)), 3),
        "r2": round(float(r2_score(yt_te, p_tipi)), 4),
        "note": "Shows how well Big-Five personality + demographics alone predict depression severity without asking symptom questions.",
    }
    print(f"\n  [Bonus TIPI+Demog -> Depression] MAE={results['tipi_demographics_benchmark']['mae']}, R2={results['tipi_demographics_benchmark']['r2']}")

    out_path = MODELS_DIR / "dass_models.joblib"
    joblib.dump(bundle, out_path, compress=3)
    print(f"Saved DASS models -> {out_path} ({out_path.stat().st_size / 1e6:.2f} MB)")
    return results


def train_text_models() -> tuple[dict, dict]:
    print("\nLoading DepSeverity text dataset...")
    df = pd.read_csv(TEXT_PATH).dropna(subset=["text", "label"]).copy()
    df["clean_text"] = df["text"].apply(clean_text)
    df = df[df["clean_text"].str.len() > 5].copy()
    df["label"] = df["label"].str.strip().str.lower()

    summary = {
        "name": "DepSeverity (Reddit Depression Severity Dataset)",
        "rows": int(len(df)),
        "label_distribution": {
            stage: int((df["label"] == stage).sum()) for stage in TEXT_STAGES
        },
        "source": "The Web Conference '22 — Early Identification of Depression Severity Levels on Reddit",
    }

    X_train, X_test, y_train, y_test = train_test_split(
        df["clean_text"].values,
        df["label"].values,
        test_size=0.2,
        random_state=42,
        stratify=df["label"].values,
    )

    models = {
        "Logistic Regression": Pipeline([
            ("tfidf", TfidfVectorizer(max_features=8000, ngram_range=(1, 2), stop_words="english", sublinear_tf=True)),
            ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", C=1.5, random_state=42)),
        ]),
        "Multinomial Naive Bayes": Pipeline([
            ("tfidf", TfidfVectorizer(max_features=8000, ngram_range=(1, 2), stop_words="english", sublinear_tf=True)),
            ("clf", MultinomialNB(alpha=0.3)),
        ]),
        "Random Forest Classifier": Pipeline([
            ("tfidf", TfidfVectorizer(max_features=5000, ngram_range=(1, 2), stop_words="english", sublinear_tf=True)),
            ("clf", RandomForestClassifier(
                n_estimators=200,
                max_depth=30,
                min_samples_leaf=2,
                class_weight="balanced",
                random_state=42,
                n_jobs=-1,
            )),
        ]),
    }

    metrics = {}
    cms = {}
    for name, pipe in models.items():
        t0 = time.time()
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)
        acc = accuracy_score(y_test, preds)
        f1_w = f1_score(y_test, preds, average="weighted")
        f1_m = f1_score(y_test, preds, average="macro")
        metrics[name] = {
            "accuracy": round(float(acc), 4),
            "f1_weighted": round(float(f1_w), 4),
            "f1_macro": round(float(f1_m), 4),
            "train_sec": round(time.time() - t0, 2),
        }
        cms[name] = confusion_matrix(y_test, preds, labels=TEXT_STAGES).tolist()
        print(f"  [Text] {name:24s} -> Acc={acc:.4f}, F1_w={f1_w:.4f}, F1_m={f1_m:.4f}")

    text_bundle = {
        "stages": TEXT_STAGES,
        "logistic_pipeline": models["Logistic Regression"],
        "rf_pipeline": models["Random Forest Classifier"],
        "nb_pipeline": models["Multinomial Naive Bayes"],
    }
    out_path = MODELS_DIR / "text_models.joblib"
    joblib.dump(text_bundle, out_path, compress=3)
    print(f"Saved text models -> {out_path} ({out_path.stat().st_size / 1e6:.2f} MB)")

    eval_out = {
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "stages": TEXT_STAGES,
        "classification": metrics,
        "confusion_matrix_lr": cms["Logistic Regression"],
        "confusion_matrix_rf": cms["Random Forest Classifier"],
    }
    return summary, eval_out


def main() -> None:
    start = time.time()
    dass_df, dass_summary = load_and_clean_dass()
    dass_results = train_dass_models(dass_df)
    text_summary, text_results = train_text_models()

    full_metrics = {
        "datasets": {
            "dass42": dass_summary,
            "depseverity": text_summary,
        },
        "dass_models": dass_results,
        "text_models": text_results,
        "methodology_note": (
            "Zero-leakage design: DASS-21 items (first 21 questions) are used as input features "
            "to predict the UNSEEN second half of DASS-42 (questions 22–42, scaled ×2 to 0–42). "
            "This evaluates real generalization rather than memorizing an arithmetic sum."
        ),
        "total_training_seconds": round(time.time() - start, 2),
    }

    metrics_path = MODELS_DIR / "metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(full_metrics, f, indent=2)

    print(f"\nAll training complete in {full_metrics['total_training_seconds']}s!")
    print(f"Metrics saved -> {metrics_path}")


if __name__ == "__main__":
    main()
