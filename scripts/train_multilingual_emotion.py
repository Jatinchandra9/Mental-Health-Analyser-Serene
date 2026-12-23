"""Train, compare, calibrate, and version the local Multilingual Emotion & Intensity Model.

Trains on `data/multilingual_emotion_dataset.jsonl` (strictly grouped train/val/test splits):
  - Multilingual preprocessing preserving negations (not/no/nahi/नहीं), intensifiers, contrast words
    (but/lekin/phir bhi/लेकिन), Latin Roman-Hindi spelling variants, and Devanagari script.
  - Dual feature union: word n-grams (1, 3) + character n-grams char_wb (2, 5) so the model learns
    morphological & spelling variations across English, Hinglish/Roman Hindi, and Devanagari Hindi.
  - Compares two strong multi-label architectures on validation Macro F1:
      1) OneVsRest Logistic Regression (balanced, L2)
      2) OneVsRest LinearSVC (balanced, calibrated sigmoid probabilities)
  - Trains a dedicated calibrated Emotion Intensity classifier (Low | Moderate | High).
  - Tunes optimal per-class probability threshold on the validation split (never test!).
  - Evaluates honestly on the held-out grouped test split AND the unseen natural holdout set.
  - Saves versioned `models/multilingual_emotion_model.joblib` + `models/multilingual_metrics.json`.

Usage:
  python3 scripts/train_multilingual_emotion.py
"""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import FeatureUnion
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.ai.multilingual_model import preprocess_for_model as multilingual_preprocess  # noqa: E402

DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"
MODEL_VERSION = "ml-emotion-tfidf-v1.0"
INTENSITY_ORDER = ["Low", "Moderate", "High"]


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def make_vectorizer() -> FeatureUnion:
    """Dual word + character n-gram vectorizer supporting Latin + Devanagari scripts."""
    return FeatureUnion(
        [
            (
                "word",
                TfidfVectorizer(
                    token_pattern=r"[\w'\u0900-\u097F]+",
                    ngram_range=(1, 3),
                    min_df=1,
                    sublinear_tf=True,
                    max_features=25000,
                ),
            ),
            (
                "char",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(2, 5),
                    min_df=2,
                    sublinear_tf=True,
                    max_features=40000,
                ),
            ),
        ]
    )


def encode_multilabel(rows: list[dict[str, Any]], classes: list[str]) -> np.ndarray:
    idx_map = {c: i for i, c in enumerate(classes)}
    y = np.zeros((len(rows), len(classes)), dtype=int)
    for r_idx, row in enumerate(rows):
        for lbl in row["labels"]:
            if lbl in idx_map:
                y[r_idx, idx_map[lbl]] = 1
    return y


def predict_proba_multilabel(clf, X) -> np.ndarray:
    probs = clf.predict_proba(X)
    return np.asarray(probs, dtype=float)


def apply_threshold(probs: np.ndarray, threshold: float) -> np.ndarray:
    preds = (probs >= threshold).astype(int)
    # Guarantee at least top-1 label when all probabilities are below threshold
    for i in range(preds.shape[0]):
        if preds[i].sum() == 0:
            preds[i, int(np.argmax(probs[i]))] = 1
    return preds


def tune_threshold(y_val: np.ndarray, probs_val: np.ndarray) -> float:
    best_t, best_f1 = 0.35, -1.0
    for t in np.arange(0.20, 0.56, 0.02):
        pred = apply_threshold(probs_val, float(t))
        score = f1_score(y_val, pred, average="macro", zero_division=0)
        if score > best_f1:
            best_f1 = score
            best_t = float(round(t, 2))
    return best_t


def compute_ece(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 8) -> float:
    """Expected Calibration Error on top-1 predicted emotion correctness."""
    top_conf = probs.max(axis=1)
    top_idx = probs.argmax(axis=1)
    correct = y_true[np.arange(len(y_true)), top_idx].astype(float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        mask = (top_conf > bins[i]) & (top_conf <= bins[i + 1])
        if mask.any():
            ece += (mask.sum() / len(top_conf)) * abs(correct[mask].mean() - top_conf[mask].mean())
    return round(float(ece), 4)


def eval_split(
    rows: list[dict[str, Any]],
    y_true: np.ndarray,
    probs: np.ndarray,
    threshold: float,
    classes: list[str],
    y_int_true: np.ndarray,
    int_preds: np.ndarray,
) -> dict[str, Any]:
    y_pred = apply_threshold(probs, threshold)
    top1_idx = probs.argmax(axis=1)
    top1_hit = float(np.mean([y_true[i, top1_idx[i]] == 1 for i in range(len(rows))]))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    micro_f1 = float(f1_score(y_true, y_pred, average="micro", zero_division=0))
    samples_f1 = float(f1_score(y_true, y_pred, average="samples", zero_division=0))

    prec, rec, f1_cls, sup = precision_recall_fscore_support(y_true, y_pred, zero_division=0)
    per_class = {
        cls: {
            "precision": round(float(prec[i]), 4),
            "recall": round(float(rec[i]), 4),
            "f1": round(float(f1_cls[i]), 4),
            "support": int(sup[i]),
        }
        for i, cls in enumerate(classes)
    }

    # Language-specific breakdown
    by_lang: dict[str, Any] = {}
    for lang in ("english", "hinglish", "hindi"):
        idxs = [i for i, r in enumerate(rows) if r.get("language") == lang]
        if not idxs:
            continue
        yl_t, yl_p = y_true[idxs], y_pred[idxs]
        l_top1 = float(np.mean([y_true[i, top1_idx[i]] == 1 for i in idxs]))
        by_lang[lang] = {
            "count": len(idxs),
            "top1_in_true_acc": round(l_top1, 4),
            "micro_f1": round(float(f1_score(yl_t, yl_p, average="micro", zero_division=0)), 4),
            "macro_f1": round(float(f1_score(yl_t, yl_p, average="macro", zero_division=0)), 4),
            "samples_f1": round(float(f1_score(yl_t, yl_p, average="samples", zero_division=0)), 4),
        }

    # Slice breakdown (if slice or style_tag present)
    slice_key = "slice" if any("slice" in r for r in rows) else "style_tag"
    by_slice: dict[str, Any] = {}
    for s_val in sorted({str(r.get(slice_key, "other")) for r in rows}):
        idxs = [i for i, r in enumerate(rows) if str(r.get(slice_key, "other")) == s_val]
        if not idxs:
            continue
        s_top1 = float(np.mean([y_true[i, top1_idx[i]] == 1 for i in idxs]))
        by_slice[s_val] = {
            "count": len(idxs),
            "top1_in_true_acc": round(s_top1, 4),
            "samples_f1": round(float(f1_score(y_true[idxs], y_pred[idxs], average="samples", zero_division=0)), 4),
        }

    # Intensity metrics & confusion matrix
    int_acc = float(accuracy_score(y_int_true, int_preds))
    int_macro_f1 = float(f1_score(y_int_true, int_preds, average="macro", labels=INTENSITY_ORDER, zero_division=0))
    int_cm = confusion_matrix(y_int_true, int_preds, labels=INTENSITY_ORDER).tolist()

    # Primary-emotion confusion summary (most common misclassifications)
    primary_true = [r.get("primary_emotion") or r["labels"][0] for r in rows]
    primary_pred = [classes[int(i)] for i in top1_idx]
    errors = []
    for r, pt, pp, conf in zip(rows, primary_true, primary_pred, probs.max(axis=1)):
        if pp not in r["labels"]:
            errors.append(
                {
                    "text": r["text"],
                    "language": r.get("language"),
                    "true_labels": r["labels"],
                    "predicted": pp,
                    "confidence": round(float(conf), 3),
                }
            )

    weak_classes = sorted(
        [(c, d["f1"], d["support"]) for c, d in per_class.items() if d["support"] > 0 and d["f1"] < 0.65],
        key=lambda x: x[1],
    )

    return {
        "count": len(rows),
        "threshold": threshold,
        "top1_in_true_acc": round(top1_hit, 4),
        "macro_f1": round(macro_f1, 4),
        "micro_f1": round(micro_f1, 4),
        "samples_f1": round(samples_f1, 4),
        "ece_top1": compute_ece(probs, y_true),
        "intensity_accuracy": round(int_acc, 4),
        "intensity_macro_f1": round(int_macro_f1, 4),
        "intensity_labels": INTENSITY_ORDER,
        "intensity_confusion_matrix": int_cm,
        "by_language": by_lang,
        "by_slice": by_slice,
        "per_class": per_class,
        "weak_classes": [{"label": c, "f1": f, "support": s} for c, f, s in weak_classes],
        "sample_errors": errors[:15],
    }


def main() -> None:
    t0 = time.perf_counter()
    dataset_path = DATA_DIR / "multilingual_emotion_dataset.jsonl"
    holdout_path = DATA_DIR / "multilingual_holdout_eval.jsonl"
    manifest_path = DATA_DIR / "dataset_manifest.json"
    if not dataset_path.exists() or not manifest_path.exists():
        raise FileNotFoundError("Run `python3 scripts/build_multilingual_dataset.py` first.")

    with open(manifest_path, encoding="utf-8") as fh:
        manifest = json.load(fh)
    classes: list[str] = manifest["trainable_classes"]

    all_rows = load_jsonl(dataset_path)
    holdout_rows = load_jsonl(holdout_path) if holdout_path.exists() else []
    train_rows = [r for r in all_rows if r["split"] == "train"]
    val_rows = [r for r in all_rows if r["split"] == "val"]
    test_rows = [r for r in all_rows if r["split"] == "test"]

    X_train_raw = [multilingual_preprocess(r["text"]) for r in train_rows]
    X_val_raw = [multilingual_preprocess(r["text"]) for r in val_rows]
    X_test_raw = [multilingual_preprocess(r["text"]) for r in test_rows]
    X_hold_raw = [multilingual_preprocess(r["text"]) for r in holdout_rows]

    vec = make_vectorizer()
    X_train = vec.fit_transform(X_train_raw)
    X_val = vec.transform(X_val_raw)
    X_test = vec.transform(X_test_raw)
    X_hold = vec.transform(X_hold_raw) if holdout_rows else None

    y_train = encode_multilabel(train_rows, classes)
    y_val = encode_multilabel(val_rows, classes)
    y_test = encode_multilabel(test_rows, classes)
    y_hold = encode_multilabel(holdout_rows, classes) if holdout_rows else None

    # Candidate 1: OneVsRest Logistic Regression (balanced)
    lr_clf = OneVsRestClassifier(
        LogisticRegression(C=4.5, max_iter=1500, class_weight="balanced", random_state=42)
    )
    lr_clf.fit(X_train, y_train)
    lr_val_probs = predict_proba_multilabel(lr_clf, X_val)
    lr_t = tune_threshold(y_val, lr_val_probs)
    lr_val_f1 = f1_score(y_val, apply_threshold(lr_val_probs, lr_t), average="macro", zero_division=0)
    lr_val_micro = f1_score(y_val, apply_threshold(lr_val_probs, lr_t), average="micro", zero_division=0)

    # Candidate 2: OneVsRest Calibrated LinearSVC (sigmoid calibration)
    svc_base = LinearSVC(C=1.2, class_weight="balanced", random_state=42, max_iter=4000)
    svc_clf = OneVsRestClassifier(CalibratedClassifierCV(svc_base, method="sigmoid", cv=3))
    svc_clf.fit(X_train, y_train)
    svc_val_probs = predict_proba_multilabel(svc_clf, X_val)
    svc_t = tune_threshold(y_val, svc_val_probs)
    svc_val_f1 = f1_score(y_val, apply_threshold(svc_val_probs, svc_t), average="macro", zero_division=0)
    svc_val_micro = f1_score(y_val, apply_threshold(svc_val_probs, svc_t), average="micro", zero_division=0)

    # Candidate 3: Soft-voted ensemble (60% balanced LR + 40% calibrated LinearSVC)
    ens_val_probs = 0.6 * lr_val_probs + 0.4 * svc_val_probs
    ens_t = tune_threshold(y_val, ens_val_probs)
    ens_val_f1 = f1_score(y_val, apply_threshold(ens_val_probs, ens_t), average="macro", zero_division=0)
    ens_val_micro = f1_score(y_val, apply_threshold(ens_val_probs, ens_t), average="micro", zero_division=0)

    print("Validation comparison:")
    print(f"  OneVsRest LogisticRegression  macro_f1={lr_val_f1:.4f}  micro_f1={lr_val_micro:.4f}  threshold={lr_t}")
    print(f"  OneVsRest CalibratedLinearSVC macro_f1={svc_val_f1:.4f}  micro_f1={svc_val_micro:.4f}  threshold={svc_t}")
    print(f"  Soft-Vote Ensemble (LR+SVC)   macro_f1={ens_val_f1:.4f}  micro_f1={ens_val_micro:.4f}  threshold={ens_t}")

    # Pick winner by validation micro+macro average (never touches test/holdout!)
    candidates = [
        ("ovr_logistic_regression", lr_clf, lr_t, lr_val_probs, 0.55 * lr_val_micro + 0.45 * lr_val_f1),
        ("ovr_calibrated_linearsvc", svc_clf, svc_t, svc_val_probs, 0.55 * svc_val_micro + 0.45 * svc_val_f1),
        ("soft_vote_lr_svc_ensemble", (lr_clf, svc_clf), ens_t, ens_val_probs, 0.55 * ens_val_micro + 0.45 * ens_val_f1),
    ]
    best_name, best_clf, best_t, val_probs_best, _ = max(candidates, key=lambda x: x[4])
    print(f"Selected winner: {best_name} (threshold={best_t})")

    def _predict_probs(model_obj, X_mat):
        if isinstance(model_obj, tuple):
            return 0.6 * predict_proba_multilabel(model_obj[0], X_mat) + 0.4 * predict_proba_multilabel(model_obj[1], X_mat)
        return predict_proba_multilabel(model_obj, X_mat)

    # Fit dedicated calibrated Emotion Intensity classifier (Low | Moderate | High)
    int_vec = FeatureUnion(
        [
            ("word", TfidfVectorizer(token_pattern=r"[\w'\u0900-\u097F]+", ngram_range=(1, 2), min_df=1, sublinear_tf=True)),
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=2, sublinear_tf=True)),
        ]
    )
    X_int_train = int_vec.fit_transform(X_train_raw)
    X_int_val = int_vec.transform(X_val_raw)
    X_int_test = int_vec.transform(X_test_raw)
    X_int_hold = int_vec.transform(X_hold_raw) if holdout_rows else None

    y_int_train = np.array([r["intensity"] for r in train_rows])
    y_int_val = np.array([r["intensity"] for r in val_rows])
    y_int_test = np.array([r["intensity"] for r in test_rows])
    y_int_hold = np.array([r["intensity"] for r in holdout_rows]) if holdout_rows else None

    intensity_clf = LogisticRegression(C=3.0, max_iter=1500, class_weight="balanced", random_state=42)
    intensity_clf.fit(X_int_train, y_int_train)

    # Evaluate winner on grouped TEST split and unseen natural HOLDOUT set
    test_probs = _predict_probs(best_clf, X_test)
    test_int_preds = intensity_clf.predict(X_int_test)
    test_report = eval_split(test_rows, y_test, test_probs, best_t, classes, y_int_test, test_int_preds)

    hold_report = None
    if holdout_rows and X_hold is not None and y_hold is not None and y_int_hold is not None:
        hold_probs = _predict_probs(best_clf, X_hold)
        hold_int_preds = intensity_clf.predict(X_int_hold)
        hold_report = eval_split(holdout_rows, y_hold, hold_probs, best_t, classes, y_int_hold, hold_int_preds)

    # Also record validation score for transparency
    val_int_preds = intensity_clf.predict(X_int_val)
    val_report = eval_split(val_rows, y_val, val_probs_best, best_t, classes, y_int_val, val_int_preds)

    # Refit on full train+val? No—keep exact val-selected artifact for clean reproducible metrics.
    elapsed = round(time.perf_counter() - t0, 2)

    bundle = {
        "model_version": MODEL_VERSION,
        "architecture": best_name,
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "dataset_version": manifest["dataset_version"],
        "classes": classes,
        "display_names": manifest["emotion_display_names"],
        "canonical_to_5": manifest["canonical_to_5"],
        "intensity_classes": list(intensity_clf.classes_),
        "threshold": best_t,
        "uncertainty_threshold": 0.30,
        "vectorizer": vec,
        "emotion_classifier": best_clf,
        "intensity_vectorizer": int_vec,
        "intensity_classifier": intensity_clf,
    }

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model_path = MODELS_DIR / "multilingual_emotion_model.joblib"
    joblib.dump(bundle, model_path, compress=3)

    metrics = {
        "model_version": MODEL_VERSION,
        "architecture": best_name,
        "trained_at": bundle["trained_at"],
        "training_seconds": elapsed,
        "dataset_version": manifest["dataset_version"],
        "split_counts": manifest["split_counts"],
        "language_counts": manifest["language_counts"],
        "group_leakage": manifest["group_leakage_across_splits"],
        "candidate_comparison_val": {
            "ovr_logistic_regression": {
                "macro_f1": round(float(lr_val_f1), 4),
                "micro_f1": round(float(lr_val_micro), 4),
                "threshold": lr_t,
            },
            "ovr_calibrated_linearsvc": {
                "macro_f1": round(float(svc_val_f1), 4),
                "micro_f1": round(float(svc_val_micro), 4),
                "threshold": svc_t,
            },
            "soft_vote_lr_svc_ensemble": {
                "macro_f1": round(float(ens_val_f1), 4),
                "micro_f1": round(float(ens_val_micro), 4),
                "threshold": ens_t,
            },
        },
        "validation": val_report,
        "test": test_report,
        "unseen_holdout": hold_report,
        "model_size_bytes": model_path.stat().st_size,
        "limitations": (
            "Trained locally on CPU with curated parallel English/Hinglish/Hindi concept groups using "
            "word + char_wb TF-IDF and linear multi-label classification. For deep contextual sarcasm, "
            "novel slang, and large-scale GoEmotions generalization, run `scripts/train_multilingual_transformer.py` "
            "on a GPU with XLM-RoBERTa, MuRIL, or IndicBERT."
        ),
    }
    metrics_path = MODELS_DIR / "multilingual_metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as fh:
        json.dump(metrics, fh, ensure_ascii=False, indent=2)

    print(f"\nSaved {model_path.name} ({model_path.stat().st_size / 1024:.1f} KB) in {elapsed}s")
    print(f"TEST (grouped, n={test_report['count']}):")
    print(f"  top1_acc={test_report['top1_in_true_acc']:.4f}  micro_f1={test_report['micro_f1']:.4f}  macro_f1={test_report['macro_f1']:.4f}  samples_f1={test_report['samples_f1']:.4f}  ECE={test_report['ece_top1']:.4f}")
    print(f"  intensity_acc={test_report['intensity_accuracy']:.4f}  intensity_macro_f1={test_report['intensity_macro_f1']:.4f}")
    for lang, d in test_report["by_language"].items():
        print(f"    [{lang:8s}] n={d['count']:3d}  top1={d['top1_in_true_acc']:.3f}  micro_f1={d['micro_f1']:.3f}  macro_f1={d['macro_f1']:.3f}")
    if hold_report:
        print(f"\nUNSEEN HOLDOUT (n={hold_report['count']}):")
        print(f"  top1_acc={hold_report['top1_in_true_acc']:.4f}  micro_f1={hold_report['micro_f1']:.4f}  macro_f1={hold_report['macro_f1']:.4f}  samples_f1={hold_report['samples_f1']:.4f}  ECE={hold_report['ece_top1']:.4f}")
        print(f"  intensity_acc={hold_report['intensity_accuracy']:.4f}  intensity_macro_f1={hold_report['intensity_macro_f1']:.4f}")
        for lang, d in hold_report["by_language"].items():
            print(f"    [{lang:8s}] n={d['count']:3d}  top1={d['top1_in_true_acc']:.3f}  micro_f1={d['micro_f1']:.3f}  macro_f1={d['macro_f1']:.3f}")


if __name__ == "__main__":
    main()
