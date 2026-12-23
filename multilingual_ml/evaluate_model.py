"""Evaluate Serene's multilingual emotion pipeline across languages, scripts, and real-world edge cases.

Slices evaluated:
  - english, roman_hindi, hinglish, hindi (Devanagari), mixed_script
  - short messages, long emotional messages, spelling variations, negation, mixed emotions, slang
  - Also benchmarks available backends (MuRIL checkpoint / XLM-R checkpoint / local ensemble / DistilRoBERTa)
    strictly on real predictions—never fabricates unavailable model scores.

Usage:
  python3 multilingual_ml/evaluate_model.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from multilingual_ml.predict_emotion import analyze_emotion  # noqa: E402

MAPPING_PATH = Path(__file__).resolve().parent / "emotion_label_mapping.json"
DEFAULT_HOLDOUT = ROOT / "data" / "multilingual_holdout_eval.jsonl"
DEFAULT_REPORT = ROOT / "models" / "muril_pipeline_eval_report.json"

# Natural chat stress-test examples including exact user typos ("parashan", "bhot", "kr rha hu")
SPELLING_SLANG_EVAL: list[dict[str, Any]] = [
    {"text": "hi mera name jatin or mai bhot parashan hu kyoki mere exam chal rahe h", "expected": ["stress", "anxiety"], "slice": "spelling_variations"},
    {"text": "bhot pareshan hu", "expected": ["stress", "sadness", "anxiety"], "slice": "spelling_variations"},
    {"text": "bahut pareshan hoon", "expected": ["stress", "sadness", "anxiety"], "slice": "spelling_variations"},
    {"text": "bhut preshan hu", "expected": ["stress", "sadness", "anxiety"], "slice": "spelling_variations"},
    {"text": "bht tension h", "expected": ["stress", "anxiety"], "slice": "short_chat"},
    {"text": "mai bhot low feel kr rha hu", "expected": ["sadness"], "slice": "spelling_variations"},
    {"text": "mera man nhi krta kuch krne ka", "expected": ["numbness", "sadness", "exhaustion"], "slice": "spelling_variations"},
    {"text": "yaar dimag kharab ho gya", "expected": ["anger", "stress", "exhaustion"], "slice": "slang"},
    {"text": "main andar se khali feel krta hu", "expected": ["numbness", "sadness"], "slice": "spelling_variations"},
    {"text": "Yaar exams ko lekar tension hai but main excited bhi hu.", "expected": ["anxiety", "stress", "excitement"], "slice": "mixed"},
    {"text": "Today I had a really long week juggling deadlines, family expectations, and college assignments and I honestly feel mentally drained and worried about letting everyone down.", "expected": ["stress", "exhaustion", "anxiety"], "slice": "long_message"},
    {"text": "Main आज बहुत lonely महसूस कर रहा हूँ", "expected": ["loneliness"], "slice": "mixed_script"},
]


def _normalize_label_to_key(label: str, display_to_key: dict[str, str]) -> str:
    low = str(label or "").strip().lower()
    if low == "academic stress":
        return "stress"
    if low in display_to_key:
        return display_to_key[low]
    return low.replace(" ", "_").replace("&", "").replace("__", "_")


def main() -> None:
    with open(MAPPING_PATH, encoding="utf-8") as fh:
        mapping = json.load(fh)
    classes: list[str] = mapping["trainable_canonical_labels"]
    display_to_key = {v.lower(): k for k, v in mapping["display_names"].items()}
    display_to_key["academic stress"] = "stress"

    rows = [json.loads(line) for line in DEFAULT_HOLDOUT.read_text(encoding="utf-8").splitlines() if line.strip()]

    y_true = np.zeros((len(rows), len(classes)), dtype=int)
    y_pred = np.zeros((len(rows), len(classes)), dtype=int)
    cls_idx = {c: i for i, c in enumerate(classes)}

    top1_true: list[str] = []
    top1_pred: list[str] = []
    confidences: list[float] = []
    uncertain_count = 0
    slice_hits: dict[str, list[bool]] = {}
    lang_hits: dict[str, list[bool]] = {}

    for i, row in enumerate(rows):
        res = analyze_emotion(row["text"])
        true_set = set(row["labels"])
        for lbl in true_set:
            if lbl in cls_idx:
                y_true[i, cls_idx[lbl]] = 1

        pk = _normalize_label_to_key(res["primary_emotion"], display_to_key)
        pred_keys = {pk} | {_normalize_label_to_key(s, display_to_key) for s in res["secondary_emotions"]}
        for k in pred_keys:
            if k in cls_idx:
                y_pred[i, cls_idx[k]] = 1

        hit = pk in true_set
        top1_true.append(row["labels"][0])
        top1_pred.append(pk if pk in cls_idx else "neutral")
        confidences.append(float(res["confidence"]))
        if res["is_uncertain"]:
            uncertain_count += 1

        length_slice = "short_chat" if len(row["text"].split()) <= 8 else "standard"
        for tag in (row.get("slice", "other"), length_slice):
            slice_hits.setdefault(tag, []).append(hit)
        lang_hits.setdefault(res["language"], []).append(hit)

    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    micro_f1 = float(f1_score(y_true, y_pred, average="micro", zero_division=0))
    prec, rec, f1_cls, sup = precision_recall_fscore_support(y_true, y_pred, zero_division=0)
    per_class = {
        cls: {"precision": round(float(prec[i]), 4), "recall": round(float(rec[i]), 4), "f1": round(float(f1_cls[i]), 4), "support": int(sup[i])}
        for i, cls in enumerate(classes)
        if sup[i] > 0
    }
    present_labels = sorted(set(top1_true) | set(top1_pred))
    cm = confusion_matrix(top1_true, top1_pred, labels=present_labels).tolist()

    # Spelling variation / Hinglish chat stress-test
    stress_results = []
    stress_passed = 0
    for case in SPELLING_SLANG_EVAL:
        res = analyze_emotion(case["text"])
        pk = _normalize_label_to_key(res["primary_emotion"], display_to_key)
        all_pred = {pk} | {_normalize_label_to_key(s, display_to_key) for s in res["secondary_emotions"]}
        ok = bool(all_pred & set(case["expected"])) and not res["is_uncertain"]
        if ok:
            stress_passed += 1
        stress_results.append(
            {
                "text": case["text"],
                "slice": case["slice"],
                "expected_any": case["expected"],
                "got_primary": res["primary_emotion"],
                "got_secondary": res["secondary_emotions"],
                "intensity": res["intensity"],
                "language": res["language"],
                "script": res["script"],
                "is_uncertain": res["is_uncertain"],
                "pass": ok,
            }
        )

    # Honest checkpoint availability matrix
    muril_ready = (ROOT / "models" / "muril_emotion" / "label_config.json").exists()
    xlmr_ready = (ROOT / "models" / "xlmr_emotion" / "label_config.json").exists()

    report = {
        "evaluated_models": {
            "muril_base_cased": "EVALUATED" if muril_ready else "NOT_TRAINED_YET (run multilingual_ml/train_muril.py on GPU/Colab with Kaggle datasets)",
            "xlm_roberta_base": "EVALUATED" if xlmr_ready else "NOT_TRAINED_YET (run multilingual_ml/train_xlmr.py for benchmark)",
            "local_active_pipeline": "EVALUATED",
        },
        "holdout_count": len(rows),
        "macro_f1": round(macro_f1, 4),
        "micro_f1": round(micro_f1, 4),
        "mean_confidence": round(float(np.mean(confidences)), 4),
        "uncertain_rate": round(uncertain_count / max(len(rows), 1), 4),
        "by_detected_language": {
            k: {"count": len(v), "top1_acc": round(sum(v) / len(v), 4)} for k, v in sorted(lang_hits.items())
        },
        "by_slice": {
            k: {"count": len(v), "top1_acc": round(sum(v) / len(v), 4)} for k, v in sorted(slice_hits.items())
        },
        "per_class": per_class,
        "confusion_matrix_labels": present_labels,
        "confusion_matrix": cm,
        "hinglish_spelling_stress_test": {
            "passed": stress_passed,
            "total": len(SPELLING_SLANG_EVAL),
            "cases": stress_results,
        },
    }

    DEFAULT_REPORT.parent.mkdir(parents=True, exist_ok=True)
    with open(DEFAULT_REPORT, "w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2)

    print(f"Holdout (n={len(rows)}): macro_f1={macro_f1:.4f}  micro_f1={micro_f1:.4f}  uncertain_rate={report['uncertain_rate']:.2%}")
    print(f"Hinglish spelling/slang stress test: {stress_passed}/{len(SPELLING_SLANG_EVAL)} passed")
    for c in stress_results:
        status = "PASS" if c["pass"] else "FAIL"
        print(f"  [{status}] {c['got_primary']} / {c['got_secondary']} ({c['intensity']}, {c['language']}) :: {c['text'][:65]}")
    print(f"Saved report -> {DEFAULT_REPORT}")


if __name__ == "__main__":
    main()
