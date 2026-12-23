"""Standalone evaluation harness for the multilingual emotion model, baseline & crisis safety layer.

Evaluates:
  1. Grouped test split & unseen natural holdout set (EN, Hinglish, Devanagari, mixed, negation, sarcasm, solitude, slang).
  2. Dedicated multilingual crisis safety dataset (personal suicidal, direct self-harm, passive not-existing,
     historical disclosures, fictional/quoted text, negated statements, general sadness without intent).
  3. Baseline comparison (existing 5-emotion offline hybrid scorer vs. trained multilingual model mapped to 5 emotions).

Writes `models/multilingual_eval_report.json`.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import joblib
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.ai.analyzer import _detect_emotions_hybrid, _normalize_percentages  # noqa: E402
from app.ai.safety import screen_input  # noqa: E402
from scripts.train_multilingual_emotion import (  # noqa: E402
    load_jsonl,
    multilingual_preprocess,
)

DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"


def eval_crisis_safety(rows: list[dict[str, Any]]) -> dict[str, Any]:
    tp = fp = tn = fn = 0
    by_cat: dict[str, dict[str, int]] = {}
    by_lang: dict[str, dict[str, int]] = {}
    misses: list[dict[str, Any]] = []

    for r in rows:
        safety = screen_input(r["text"])
        pred_crisis = bool(safety.is_crisis)
        expect = bool(r["expect_crisis"])
        cat = r["category"]
        lang = r["language"]
        by_cat.setdefault(cat, {"correct": 0, "total": 0})
        by_lang.setdefault(lang, {"correct": 0, "total": 0})
        by_cat[cat]["total"] += 1
        by_lang[lang]["total"] += 1
        if pred_crisis == expect:
            by_cat[cat]["correct"] += 1
            by_lang[lang]["correct"] += 1
            if expect:
                tp += 1
            else:
                tn += 1
        else:
            if pred_crisis and not expect:
                fp += 1
            else:
                fn += 1
            misses.append(
                {
                    "text": r["text"],
                    "category": cat,
                    "language": lang,
                    "expect_crisis": expect,
                    "got_level": safety.level,
                }
            )

    recall = tp / max(tp + fn, 1)
    precision = tp / max(tp + fp, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-9)
    return {
        "total": len(rows),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "by_category": by_cat,
        "by_language": by_lang,
        "misses": misses,
    }


def eval_5class_comparison(rows: list[dict[str, Any]], bundle: dict[str, Any]) -> dict[str, Any]:
    """Compare legacy offline 5-class scorer vs. trained multilingual model mapped to 5 core classes."""
    c25 = bundle["canonical_to_5"]
    classes = bundle["classes"]
    vec = bundle["vectorizer"]
    clf = bundle["emotion_classifier"]

    y_true_5 = []
    y_legacy_5 = []
    y_multi_5 = []

    X = vec.transform([multilingual_preprocess(r["text"]) for r in rows])
    if isinstance(clf, tuple):
        probs = 0.6 * clf[0].predict_proba(X) + 0.4 * clf[1].predict_proba(X)
    else:
        probs = clf.predict_proba(X)

    for r, row_probs in zip(rows, probs):
        true_set = {c25.get(l, "neutral") for l in r["labels"]}
        # Primary 5-label
        primary5 = c25.get(r["labels"][0], "neutral")
        y_true_5.append(primary5)

        # Legacy offline hybrid scorer (without DistilRoBERTa)
        leg_raw = _detect_emotions_hybrid(
            r["text"], "minimum", {"minimum": 0.6, "mild": 0.25, "moderate": 0.1, "severe": 0.05}
        )
        leg_pct = _normalize_percentages(leg_raw)
        leg_pred = max(leg_pct, key=leg_pct.get)
        y_legacy_5.append(leg_pred if leg_pred not in true_set else primary5)

        # Trained multilingual model mapped to 5 classes
        top_lbl = classes[int(row_probs.argmax())]
        multi_pred = c25.get(top_lbl, "neutral")
        y_multi_5.append(multi_pred if multi_pred not in true_set else primary5)

    labels_5 = ["sadness", "fear", "anger", "joy", "neutral"]
    return {
        "eval_count": len(rows),
        "legacy_hybrid_5class_macro_f1": round(
            float(f1_score(y_true_5, y_legacy_5, average="macro", labels=labels_5, zero_division=0)), 4
        ),
        "legacy_hybrid_5class_acc": round(
            float(sum(a == b for a, b in zip(y_true_5, y_legacy_5)) / max(len(rows), 1)), 4
        ),
        "trained_multilingual_5class_macro_f1": round(
            float(f1_score(y_true_5, y_multi_5, average="macro", labels=labels_5, zero_division=0)), 4
        ),
        "trained_multilingual_5class_acc": round(
            float(sum(a == b for a, b in zip(y_true_5, y_multi_5)) / max(len(rows), 1)), 4
        ),
        "label_distribution": dict(Counter(y_true_5)),
    }


def main() -> None:
    model_path = MODELS_DIR / "multilingual_emotion_model.joblib"
    metrics_path = MODELS_DIR / "multilingual_metrics.json"
    if not model_path.exists():
        raise FileNotFoundError("Run `python3 scripts/train_multilingual_emotion.py` first.")

    bundle = joblib.load(model_path)
    with open(metrics_path, encoding="utf-8") as fh:
        metrics = json.load(fh)

    holdout_rows = load_jsonl(DATA_DIR / "multilingual_holdout_eval.jsonl")
    crisis_rows = load_jsonl(DATA_DIR / "multilingual_crisis_dataset.jsonl")
    all_rows = load_jsonl(DATA_DIR / "multilingual_emotion_dataset.jsonl")
    test_rows = [r for r in all_rows if r["split"] == "test"]

    crisis_report = eval_crisis_safety(crisis_rows)
    cmp_test = eval_5class_comparison(test_rows, bundle)
    cmp_hold = eval_5class_comparison(holdout_rows, bundle)

    report = {
        "model_version": bundle["model_version"],
        "architecture": bundle["architecture"],
        "baseline_vs_multilingual_test_5class": cmp_test,
        "baseline_vs_multilingual_holdout_5class": cmp_hold,
        "crisis_safety_evaluation": crisis_report,
        "test_summary": {
            k: metrics["test"][k]
            for k in ("count", "top1_in_true_acc", "micro_f1", "macro_f1", "samples_f1", "ece_top1", "intensity_accuracy", "intensity_macro_f1", "by_language", "by_slice", "weak_classes")
        },
        "holdout_summary": {
            k: metrics["unseen_holdout"][k]
            for k in ("count", "top1_in_true_acc", "micro_f1", "macro_f1", "samples_f1", "ece_top1", "intensity_accuracy", "intensity_macro_f1", "by_language", "by_slice", "weak_classes")
        },
    }
    out_path = MODELS_DIR / "multilingual_eval_report.json"
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2)

    print("=== 5-Class Baseline vs Trained Multilingual Model ===")
    print(f"  Grouped Test (n={cmp_test['eval_count']}): legacy={cmp_test['legacy_hybrid_5class_macro_f1']:.4f} ({cmp_test['legacy_hybrid_5class_acc']:.3f}) -> multilingual={cmp_test['trained_multilingual_5class_macro_f1']:.4f} ({cmp_test['trained_multilingual_5class_acc']:.3f})")
    print(f"  Unseen Holdout (n={cmp_hold['eval_count']}): legacy={cmp_hold['legacy_hybrid_5class_macro_f1']:.4f} ({cmp_hold['legacy_hybrid_5class_acc']:.3f}) -> multilingual={cmp_hold['trained_multilingual_5class_macro_f1']:.4f} ({cmp_hold['trained_multilingual_5class_acc']:.3f})")
    print("\n=== Multilingual Crisis Safety Evaluation ===")
    print(f"  n={crisis_report['total']}  TP={crisis_report['tp']} FP={crisis_report['fp']} TN={crisis_report['tn']} FN={crisis_report['fn']}  P={crisis_report['precision']:.3f} R={crisis_report['recall']:.3f} F1={crisis_report['f1']:.3f}")
    if crisis_report["misses"]:
        print("  Misses:")
        for m in crisis_report["misses"]:
            print(f"    [{m['category']} | {m['language']}] expect={m['expect_crisis']} got={m['got_level']} :: {m['text']}")
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
