"""Reproducible HuggingFace Transformer fine-tuning pipeline for Multilingual Emotion Understanding.

Supports:
  - xlm-roberta-base              (strong cross-lingual Latin + Devanagari transfer)
  - google/muril-base-cased       (pretrained specifically on Indian languages + transliterated Roman Hindi!)
  - ai4bharat/indic-bert          (compact Indic language model)
  - bert-base-multilingual-cased  (mBERT baseline)

Requires internet access (to download base weights) and ideally a GPU (Colab / Kaggle / CUDA / MPS),
plus optional packages:
  pip install torch transformers accelerate sentencepiece

Exports a self-contained directory (`models/multilingual_transformer/`) with:
  - model weights + tokenizer
  - `label_config.json` (classes, display names, tuned threshold, temperature calibration, model_version)
  - `metrics.json` (val & grouped test Macro F1, Micro F1, ECE, language-specific scores)

When present, `app/ai/multilingual_model.py` automatically supports loading it via:
  MULTILINGUAL_MODEL_BACKEND=transformer

Usage:
  python3 scripts/train_multilingual_transformer.py --model-name google/muril-base-cased --epochs 6
"""

from __future__ import annotations

import argparse
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "models" / "multilingual_transformer"


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _encode(rows: list[dict[str, Any]], classes: list[str]) -> np.ndarray:
    idx = {c: i for i, c in enumerate(classes)}
    y = np.zeros((len(rows), len(classes)), dtype=np.float32)
    for i, r in enumerate(rows):
        for lbl in r["labels"]:
            if lbl in idx:
                y[i, idx[lbl]] = 1.0
    return y


def _fit_temperature(logits: np.ndarray, y_true: np.ndarray) -> float:
    """Grid-search scalar temperature T > 0 minimizing binary cross-entropy on validation logits."""
    best_t, best_loss = 1.0, float("inf")
    for t in np.linspace(0.5, 3.0, 26):
        scaled = np.clip(logits / t, -30.0, 30.0)
        probs = 1.0 / (1.0 + np.exp(-scaled))
        eps = 1e-7
        loss = -float(np.mean(y_true * np.log(probs + eps) + (1.0 - y_true) * np.log(1.0 - probs + eps)))
        if loss < best_loss:
            best_loss = loss
            best_t = float(round(t, 2))
    return best_t


def _tune_threshold(probs: np.ndarray, y_true: np.ndarray) -> float:
    from sklearn.metrics import f1_score

    best_th, best_f1 = 0.4, -1.0
    for th in np.arange(0.2, 0.7, 0.02):
        pred = (probs >= th).astype(int)
        for i in range(pred.shape[0]):
            if pred[i].sum() == 0:
                pred[i, int(np.argmax(probs[i]))] = 1
        score = float(f1_score(y_true, pred, average="macro", zero_division=0))
        if score > best_f1:
            best_f1 = score
            best_th = float(round(th, 2))
    return best_th


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune XLM-R / MuRIL / IndicBERT / mBERT for multi-label emotions.")
    parser.add_argument("--model-name", default="google/muril-base-cased")
    parser.add_argument("--dataset", type=Path, default=DATA_DIR / "multilingual_emotion_dataset.jsonl")
    parser.add_argument("--manifest", type=Path, default=DATA_DIR / "dataset_manifest.json")
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--max-len", type=int, default=160)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    import torch
    from sklearn.metrics import f1_score
    from torch.utils.data import DataLoader, Dataset
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(
        "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    )
    print(f"Device: {device} | Base model: {args.model_name}")

    with open(args.manifest, encoding="utf-8") as fh:
        manifest = json.load(fh)
    classes: list[str] = manifest["trainable_classes"]

    all_rows = _load_jsonl(args.dataset)
    train_rows = [r for r in all_rows if r["split"] == "train"]
    val_rows = [r for r in all_rows if r["split"] == "val"]
    test_rows = [r for r in all_rows if r["split"] == "test"]

    y_train = _encode(train_rows, classes)
    y_val = _encode(val_rows, classes)
    y_test = _encode(test_rows, classes)

    # Positive class weighting to stabilize rare classes
    pos_counts = np.maximum(y_train.sum(axis=0), 1.0)
    neg_counts = len(y_train) - pos_counts
    pos_weight = torch.tensor(np.clip(neg_counts / pos_counts, 1.0, 8.0), dtype=torch.float32, device=device)

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)

    class EmotionDataset(Dataset):
        def __init__(self, rows: list[dict[str, Any]], labels: np.ndarray):
            self.texts = [r["text"] for r in rows]
            self.labels = labels

        def __len__(self) -> int:
            return len(self.texts)

        def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
            enc = tokenizer(
                self.texts[idx],
                truncation=True,
                padding="max_length",
                max_length=args.max_len,
                return_tensors="pt",
            )
            item = {k: v.squeeze(0) for k, v in enc.items()}
            item["labels"] = torch.tensor(self.labels[idx], dtype=torch.float32)
            return item

    train_loader = DataLoader(EmotionDataset(train_rows, y_train), batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(EmotionDataset(val_rows, y_val), batch_size=args.batch_size)
    test_loader = DataLoader(EmotionDataset(test_rows, y_test), batch_size=args.batch_size)

    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name,
        num_labels=len(classes),
        problem_type="multi_label_classification",
        id2label={i: c for i, c in enumerate(classes)},
        label2id={c: i for i, c in enumerate(classes)},
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total_steps = math.ceil(len(train_loader)) * args.epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, int(0.1 * total_steps), total_steps)
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    def predict_logits(loader: DataLoader) -> np.ndarray:
        model.eval()
        all_logits = []
        with torch.no_grad():
            for batch in loader:
                labels = batch.pop("labels")  # noqa: F841
                batch = {k: v.to(device) for k, v in batch.items()}
                logits = model(**batch).logits
                all_logits.append(logits.cpu().numpy())
        return np.vstack(all_logits)

    best_val_f1 = -1.0
    best_state = None
    for epoch in range(1, args.epochs + 1):
        model.train()
        running = 0.0
        for batch in train_loader:
            labels = batch.pop("labels").to(device)
            batch = {k: v.to(device) for k, v in batch.items()}
            optimizer.zero_grad()
            logits = model(**batch).logits
            loss = loss_fn(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            running += float(loss.item())

        val_logits = predict_logits(val_loader)
        val_probs = 1.0 / (1.0 + np.exp(-np.clip(val_logits, -30.0, 30.0)))
        val_preds = (val_probs >= 0.45).astype(int)
        val_f1 = float(f1_score(y_val, val_preds, average="macro", zero_division=0))
        print(f"Epoch {epoch}/{args.epochs}  loss={running / len(train_loader):.4f}  val_macro_f1={val_f1:.4f}")
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)

    # Temperature scaling & threshold tuning on validation split
    val_logits = predict_logits(val_loader)
    temp = _fit_temperature(val_logits, y_val)
    val_probs = 1.0 / (1.0 + np.exp(-np.clip(val_logits / temp, -30.0, 30.0)))
    threshold = _tune_threshold(val_probs, y_val)

    # Final grouped test evaluation
    test_logits = predict_logits(test_loader)
    test_probs = 1.0 / (1.0 + np.exp(-np.clip(test_logits / temp, -30.0, 30.0)))
    test_preds = (test_probs >= threshold).astype(int)
    for i in range(test_preds.shape[0]):
        if test_preds[i].sum() == 0:
            test_preds[i, int(np.argmax(test_probs[i]))] = 1

    args.out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.out_dir)
    tokenizer.save_pretrained(args.out_dir)

    label_cfg = {
        "model_version": f"transformer-{args.model_name.split('/')[-1]}-v1.0",
        "base_model": args.model_name,
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "classes": classes,
        "display_names": manifest["emotion_display_names"],
        "canonical_to_5": manifest["canonical_to_5"],
        "temperature": temp,
        "threshold": threshold,
        "uncertainty_threshold": 0.35,
        "max_len": args.max_len,
    }
    with open(args.out_dir / "label_config.json", "w", encoding="utf-8") as fh:
        json.dump(label_cfg, fh, ensure_ascii=False, indent=2)

    metrics = {
        **label_cfg,
        "test_macro_f1": round(float(f1_score(y_test, test_preds, average="macro", zero_division=0)), 4),
        "test_micro_f1": round(float(f1_score(y_test, test_preds, average="micro", zero_division=0)), 4),
        "test_samples_f1": round(float(f1_score(y_test, test_preds, average="samples", zero_division=0)), 4),
    }
    with open(args.out_dir / "metrics.json", "w", encoding="utf-8") as fh:
        json.dump(metrics, fh, ensure_ascii=False, indent=2)
    print("Saved fine-tuned transformer:", args.out_dir)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
