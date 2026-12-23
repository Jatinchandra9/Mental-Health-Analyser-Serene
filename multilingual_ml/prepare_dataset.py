"""Inspect, unify, clean, balance, and split multilingual emotion datasets for MuRIL / XLM-R.

Supports real local copies of:
  - EmoHi-58K (Kaggle: debadityashome/emohi58k-finegrained-hindi-emotion-datatext)
  - Hinglish Emotion Dataset (~25,686 rows from Kaggle)
  - GoEmotions (Google Research 27 emotions + Neutral)
  - HinEmo-9 (Zenodo 22041925 / github.com/im-rakeshsahani/hinemo9)
  - Serene's existing curated parallel dataset (`data/multilingual_emotion_dataset.jsonl`)

NEVER downloads or fabricates unavailable datasets. Any missing external dataset is clearly reported
as `NOT_FOUND` with its official source link so you can place it in `data/external/`.

Unified JSONL schema:
  text, language, script, emotion_labels, source_dataset, source_id, label_confidence, split

Usage:
  python3 multilingual_ml/prepare_dataset.py --inspect-only
  python3 multilingual_ml/prepare_dataset.py --out data/unified_multilingual_emotions.jsonl
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from multilingual_ml.hinglish_normalizer import detect_language_detailed  # noqa: E402

MAPPING_PATH = Path(__file__).resolve().parent / "emotion_label_mapping.json"
EXTERNAL_DIR = ROOT / "data" / "external"
DEFAULT_OUT = ROOT / "data" / "unified_multilingual_emotions.jsonl"
DEFAULT_REPORT = ROOT / "data" / "unified_dataset_report.json"

DATASET_URLS = {
    "emohi58k": "https://www.kaggle.com/datasets/debadityashome/emohi58k-finegrained-hindi-emotion-datatext",
    "hinglish_emotion": "https://www.kaggle.com/datasets?search=Hinglish%20emotion%20detection",
    "goemotions": "https://github.com/google-research/google-research/tree/master/goemotions",
    "hinemo9": "https://zenodo.org/records/22041925",
}


def _fp(text: str) -> str:
    norm = re.sub(r"\s+", " ", text.lower().strip())
    norm = re.sub(r"[^\w\u0900-\u097F\s]", "", norm)
    return hashlib.sha1(norm.encode("utf-8")).hexdigest()[:14]


def _load_mapping() -> dict[str, Any]:
    with open(MAPPING_PATH, encoding="utf-8") as fh:
        return json.load(fh)


def _detect_csv_schema(path: Path) -> dict[str, Any]:
    """Inspect a CSV/TSV file's format, columns, missing values, and sample label distribution."""
    delim = "\t" if path.suffix.lower() == ".tsv" else ","
    row_count = 0
    missing_text = 0
    columns: list[str] = []
    sample_rows: list[dict[str, str]] = []
    with open(path, encoding="utf-8", errors="replace", newline="") as fh:
        reader = csv.DictReader(fh, delimiter=delim)
        columns = list(reader.fieldnames or [])
        for row in reader:
            row_count += 1
            if row_count <= 3:
                sample_rows.append(dict(row))
            txt = row.get("text") or row.get("Text") or row.get("sentence") or row.get("tweet") or row.get("comment") or ""
            if not str(txt).strip():
                missing_text += 1
    return {
        "file": str(path.relative_to(ROOT)),
        "format": path.suffix.lower().lstrip("."),
        "columns": columns,
        "row_count": row_count,
        "missing_text_rows": missing_text,
        "sample_rows": sample_rows,
    }


def _pick_text_col(cols: list[str]) -> str | None:
    for cand in ("text", "Text", "sentence", "Sentence", "tweet", "comment", "content", "message", "hindi_text"):
        if cand in cols:
            return cand
    return None


def _pick_label_col(cols: list[str]) -> str | None:
    for cand in ("label", "Label", "emotion", "Emotion", "emotions", "sentiment", "category", "labels"):
        if cand in cols:
            return cand
    return None


def _map_labels(raw_label: str, dataset_map: dict[str, Any]) -> list[str]:
    if not raw_label:
        return []
    parts = [p.strip().lower() for p in re.split(r"[,;|/]+", str(raw_label)) if p.strip()]
    mapped: set[str] = set()
    for p in parts:
        target = dataset_map.get(p)
        if isinstance(target, list):
            mapped.update(target)
    return sorted(mapped)


def _ingest_external_file(
    path: Path,
    source_name: str,
    dataset_map: dict[str, Any],
    seen_fps: set[str],
    default_conf: float = 0.85,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    delim = "\t" if path.suffix.lower() == ".tsv" else ","
    records: list[dict[str, Any]] = []
    skipped_unmapped = 0
    skipped_dupe = 0
    skipped_empty = 0

    with open(path, encoding="utf-8", errors="replace", newline="") as fh:
        reader = csv.DictReader(fh, delimiter=delim)
        cols = list(reader.fieldnames or [])
        text_col = _pick_text_col(cols)
        label_col = _pick_label_col(cols)
        # GoEmotions wide binary-column format check
        binary_cols = [c for c in cols if c.lower() in dataset_map and isinstance(dataset_map.get(c.lower()), list)]
        is_wide = label_col is None and len(binary_cols) >= 5

        if text_col is None:
            return [], {"status": "error", "reason": f"No text column found in {cols}"}

        for idx, row in enumerate(reader):
            txt = str(row.get(text_col) or "").strip()
            if not txt:
                skipped_empty += 1
                continue
            fp = _fp(txt)
            if fp in seen_fps:
                skipped_dupe += 1
                continue
            if is_wide:
                mapped = sorted(
                    {m for c in binary_cols if str(row.get(c, "0")).strip() in ("1", "true", "True") for m in dataset_map[c.lower()]}
                )
            else:
                mapped = _map_labels(str(row.get(label_col) or ""), dataset_map)
            if not mapped:
                skipped_unmapped += 1
                continue
            seen_fps.add(fp)
            info = detect_language_detailed(txt)
            records.append(
                {
                    "text": txt,
                    "language": info["language"],
                    "script": info["script"],
                    "emotion_labels": mapped,
                    "source_dataset": source_name,
                    "source_id": str(row.get("id") or f"{source_name}_{idx}"),
                    "label_confidence": default_conf,
                    "split": "unassigned",
                }
            )
    return records, {
        "status": "loaded",
        "loaded_rows": len(records),
        "skipped_empty": skipped_empty,
        "skipped_duplicates": skipped_dupe,
        "skipped_unmapped": skipped_unmapped,
        "wide_format": is_wide,
        "columns": cols,
    }


def _assign_splits(records: list[dict[str, Any]], seed: int = 42) -> None:
    """Assign 75% train / 12.5% val / 12.5% test deterministically (preserving pre-assigned splits)."""
    rng = random.Random(seed)
    unassigned = [r for r in records if r["split"] == "unassigned"]
    by_primary: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in unassigned:
        by_primary[r["emotion_labels"][0]].append(r)

    for lbl, group in sorted(by_primary.items()):
        rng.shuffle(group)
        n = len(group)
        n_test = max(1, round(n * 0.125)) if n >= 8 else 0
        n_val = max(1, round(n * 0.125)) if n >= 8 else 0
        for idx, rec in enumerate(group):
            if idx < n_test:
                rec["split"] = "test"
            elif idx < n_test + n_val:
                rec["split"] = "val"
            else:
                rec["split"] = "train"


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect and prepare unified multilingual emotion dataset.")
    parser.add_argument("--emohi58k", type=Path, default=None, help="Path to EmoHi-58K CSV/TSV.")
    parser.add_argument("--hinglish", type=Path, default=None, help="Path to Hinglish Emotion CSV/TSV.")
    parser.add_argument("--goemotions", type=Path, default=None, help="Path to GoEmotions CSV/TSV.")
    parser.add_argument("--hinemo9", type=Path, default=None, help="Path to HinEmo-9 CSV/TSV.")
    parser.add_argument("--include-local-curated", action="store_true", default=True)
    parser.add_argument("--inspect-only", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    args = parser.parse_args()

    mapping_doc = _load_mapping()
    dataset_maps = mapping_doc["dataset_mappings"]
    sources: dict[str, Path | None] = {
        "emohi58k": args.emohi58k,
        "hinglish_emotion": args.hinglish,
        "goemotions": args.goemotions,
        "hinemo9": args.hinemo9,
    }
    # Auto-discover if placed inside data/external/<name>.csv|tsv
    for name in list(sources.keys()):
        if sources[name] is None and EXTERNAL_DIR.exists():
            for ext in (".csv", ".tsv"):
                cand = EXTERNAL_DIR / f"{name}{ext}"
                if cand.exists():
                    sources[name] = cand
                    break

    report: dict[str, Any] = {
        "taxonomy_version": mapping_doc["taxonomy_version"],
        "sources": {},
    }
    all_records: list[dict[str, Any]] = []
    seen_fps: set[str] = set()

    # 1. Inspect / ingest external Kaggle / GitHub / Zenodo datasets if locally present
    for name, path in sources.items():
        if path is None or not path.exists():
            report["sources"][name] = {
                "status": "NOT_FOUND",
                "note": "Place local CSV/TSV in data/external/ or pass CLI flag. Never fabricated or auto-downloaded.",
                "url": DATASET_URLS[name],
            }
            continue
        if args.inspect_only:
            report["sources"][name] = {"status": "found", **_detect_csv_schema(path)}
        else:
            recs, meta = _ingest_external_file(path, name, dataset_maps[name], seen_fps)
            report["sources"][name] = meta
            all_records.extend(recs)

    # 2. Include Serene's existing curated leak-free dataset (always present locally)
    local_path = ROOT / "data" / "multilingual_emotion_dataset.jsonl"
    if args.include_local_curated and local_path.exists():
        local_loaded = 0
        with open(local_path, encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                rec = json.loads(line)
                txt = str(rec.get("text") or "").strip()
                fp = _fp(txt)
                if fp in seen_fps:
                    continue
                seen_fps.add(fp)
                info = detect_language_detailed(txt)
                all_records.append(
                    {
                        "text": txt,
                        "language": info["language"],
                        "script": info["script"],
                        "emotion_labels": list(rec["labels"]),
                        "source_dataset": "serene_curated_v1",
                        "source_id": str(rec.get("id", f"cur_{local_loaded}")),
                        "label_confidence": 0.95,
                        "split": str(rec.get("split", "train")),
                    }
                )
                local_loaded += 1
        report["sources"]["serene_curated_v1"] = {
            "status": "loaded" if not args.inspect_only else "found",
            "rows": local_loaded,
            "file": str(local_path.relative_to(ROOT)),
        }

    if not args.inspect_only:
        _assign_splits(all_records, seed=args.seed)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as fh:
            for rec in all_records:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

        report["unified_output"] = str(args.out.relative_to(ROOT))
        report["total_rows"] = len(all_records)
        report["split_counts"] = dict(Counter(r["split"] for r in all_records))
        report["language_counts"] = dict(Counter(r["language"] for r in all_records))
        report["script_counts"] = dict(Counter(r["script"] for r in all_records))
        report["label_counts"] = dict(Counter(lbl for r in all_records for lbl in r["emotion_labels"]).most_common())

    args.report.parent.mkdir(parents=True, exist_ok=True)
    with open(args.report, "w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2)

    print(f"Dataset inspection/preparation complete -> {args.report}")
    for name, meta in report["sources"].items():
        print(f"  [{name:18s}] {meta.get('status')}")
    if not args.inspect_only:
        print(f"  Unified rows: {report['total_rows']} | splits={report['split_counts']}")
        print(f"  Languages:    {report['language_counts']}")
        print(f"  Scripts:      {report['script_counts']}")


if __name__ == "__main__":
    main()
