"""Fine-tune `google/muril-base-cased` for multi-label English, Hindi, Roman Hindi & Hinglish emotions.

Key features:
  - Device auto-detection: CUDA -> Apple Silicon MPS -> CPU fallback (never assumes CUDA!).
  - Multi-label objective: BCEWithLogitsLoss with capped positive class weights (handles imbalance).
  - Dynamic padding (`DataCollatorWithPadding`) & mixed precision (`fp16` on CUDA when supported).
  - Validation Macro F1 checkpointing + early stopping (`early_stopping_patience`).
  - Per-class threshold calibration on the VALIDATION split (NOT hardcoded 0.5!) saved to
    `multilingual_ml/emotion_thresholds.json` and inside the model checkpoint directory.
  - Optional Hinglish normalization view (`--use-normalized`) preserving original text untouched.
  - Never retrains on Flask server startup.

Usage (Mac MPS / Colab CUDA / CPU):
  pip install torch transformers datasets accelerate scikit-learn sentencepiece
  python3 multilingual_ml/train_muril.py \
      --dataset data/unified_multilingual_emotions.jsonl \
      --epochs 5 --batch-size 16 --lr 2e-5
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from multilingual_ml.hinglish_normalizer import normalize_hinglish_text  # noqa: E402

PKG_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG = PKG_DIR / "model_config.json"
DEFAULT_MAPPING = PKG_DIR / "emotion_label_mapping.json"
DEFAULT_THRESHOLDS = PKG_DIR / "emotion_thresholds.json"


def select_device():
    import torch

    if torch.cuda.is_available():
        return torch.device("cuda"), "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps"), "mps"
    return torch.device("cpu"), "cpu"


def load_unified_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def encode_targets(rows: list[dict[str, Any]], classes: list[str]) -> np.ndarray:
    idx = {c: i for i, c in enumerate(classes)}
    y = np.zeros((len(rows), len(classes)), dtype=np.float32)
    for i, r in enumerate(rows):
        for lbl in r.get("emotion_labels") or r.get("labels") or []:
            if lbl in idx:
                y[i, idx[lbl]] = 1.0
    return y


def calibrate_per_class_thresholds(probs: np.ndarray, y_true: np.ndarray, classes: list[str]) -> dict[str, float]:
    """Tune individual F1-optimal probability threshold per class strictly on the validation set."""
    from sklearn.metrics import f1_score

    thresholds: dict[str, float] = {}
    for c_idx, cls in enumerate(classes):
        col_y = y_true[:, c_idx]
        if col_y.sum() == 0:
            thresholds[cls] = 0.45
            continue
        col_p = probs[:, c_idx]
        best_t, best_f1 = 0.45, -1.0
        for t in np.arange(0.28, 0.76, 0.02):
            score = float(f1_score(col_y, (col_p >= t).astype(int), zero_division=0))
            if score > best_f1:
                best_f1 = score
                best_t = float(round(t, 2))
        thresholds[cls] = best_t
    return thresholds


def _resolve_model_source(model_name: str) -> tuple[str, bool]:
    """Prefer local Hugging Face snapshot directory when cached (avoids offline network checks)."""
    p = Path(model_name)
    if p.exists():
        return str(p), True
    cache_slug = f"models--{model_name.replace('/', '--')}"
    snaps = sorted(
        glob.glob(os.path.expanduser(f"~/.cache/huggingface/hub/{cache_slug}/snapshots/*")),
        reverse=True,
    )
    for s in snaps:
        if (Path(s) / "config.json").exists() and (
            (Path(s) / "model.safetensors").exists() or (Path(s) / "pytorch_model.bin").exists()
        ):
            return s, True
    return model_name, False


def apply_per_class_thresholds(probs: np.ndarray, thresholds: dict[str, float], classes: list[str]) -> np.ndarray:
    preds = np.zeros_like(probs, dtype=int)
    for c_idx, cls in enumerate(classes):
        preds[:, c_idx] = (probs[:, c_idx] >= float(thresholds.get(cls, 0.42))).astype(int)
    for i in range(preds.shape[0]):
        if preds[i].sum() == 0:
            preds[i, int(np.argmax(probs[i]))] = 1
    return preds


def train_transformer(
    *,
    model_name: str,
    output_dir: Path,
    dataset_path: Path,
    epochs: int,
    batch_size: int,
    lr: float,
    max_length: int,
    patience: int,
    pos_weight_cap: float,
    use_normalized: bool,
    seed: int,
    save_global_thresholds: bool = False,
) -> dict[str, Any]:
    """Shared reproducible trainer used by both `train_muril.py` and `train_xlmr.py`."""
    import torch
    from sklearn.metrics import f1_score
    from torch.utils.data import DataLoader, Dataset
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        DataCollatorWithPadding,
        get_linear_schedule_with_warmup,
    )

    torch.manual_seed(seed)
    np.random.seed(seed)
    device, device_name = select_device()
    use_fp16 = device_name == "cuda"
    print(f"Training {model_name} on device={device_name} (fp16={use_fp16})")

    with open(DEFAULT_MAPPING, encoding="utf-8") as fh:
        mapping = json.load(fh)
    classes: list[str] = mapping["trainable_canonical_labels"]
    display_names: dict[str, str] = mapping["display_names"]

    rows = load_unified_jsonl(dataset_path)
    train_rows = [r for r in rows if r["split"] == "train"]
    val_rows = [r for r in rows if r["split"] == "val"]
    test_rows = [r for r in rows if r["split"] == "test"]
    print(f"Loaded splits: train={len(train_rows)}, val={len(val_rows)}, test={len(test_rows)}")

    y_train = encode_targets(train_rows, classes)
    y_val = encode_targets(val_rows, classes)
    y_test = encode_targets(test_rows, classes)

    # Class balance: sqrt(neg/pos) capped cleanly keeps logits calibrated without collapsing to all-negative
    pos_counts = np.maximum(y_train.sum(axis=0), 1.0)
    neg_counts = np.maximum(len(y_train) - pos_counts, 1.0)
    balanced_w = np.sqrt(neg_counts / pos_counts)
    pos_weight = torch.tensor(
        np.clip(balanced_w, 1.0, pos_weight_cap),
        dtype=torch.float32,
        device=device,
    )

    model_source, is_local = _resolve_model_source(model_name)
    if is_local:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
    tokenizer = AutoTokenizer.from_pretrained(model_source, local_files_only=is_local)

    class MultiLabelDataset(Dataset):
        def __init__(self, items: list[dict[str, Any]], targets: np.ndarray):
            self.items = items
            self.targets = targets

        def __len__(self) -> int:
            return len(self.items)

        def __getitem__(self, idx: int) -> dict[str, Any]:
            txt = str(self.items[idx]["text"])
            if use_normalized:
                txt = normalize_hinglish_text(txt)
            enc = tokenizer(txt, truncation=True, max_length=max_length)
            enc["labels"] = self.targets[idx].tolist()
            return enc

    base_collator = DataCollatorWithPadding(tokenizer=tokenizer, padding=True)

    def collate_fn(features: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        labels = torch.tensor([f.pop("labels") for f in features], dtype=torch.float32)
        batch = base_collator(features)
        batch["labels"] = labels
        return batch

    train_loader = DataLoader(MultiLabelDataset(train_rows, y_train), batch_size=batch_size, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(MultiLabelDataset(val_rows, y_val), batch_size=batch_size, collate_fn=collate_fn)
    test_loader = DataLoader(MultiLabelDataset(test_rows, y_test), batch_size=batch_size, collate_fn=collate_fn)

    model = AutoModelForSequenceClassification.from_pretrained(
        model_source,
        num_labels=len(classes),
        problem_type="multi_label_classification",
        id2label={i: c for i, c in enumerate(classes)},
        label2id={c: i for i, c in enumerate(classes)},
        local_files_only=is_local,
    ).to(device)

    # MuRIL's pretrained layer-11 output LayerNorm has ~0.015 weights, which shrinks [CLS] std to ~0.0003
    # and starves a fresh sequence classification head of gradients. Restore healthy LayerNorm/pooler scale.
    if hasattr(model, "bert") and hasattr(model.bert, "encoder") and len(model.bert.encoder.layer) > 0:
        last_ln = model.bert.encoder.layer[-1].output.LayerNorm
        with torch.no_grad():
            if float(last_ln.weight.abs().mean().item()) < 0.08:
                last_ln.weight.mul_(20.0)
                if model.bert.pooler is not None:
                    model.bert.pooler.dense.weight.mul_(3.0)

    # Differential LR: top layer / pooler / classifier adapt cleanly while preserving lower multilingual encoder
    top_names = ("classifier.", "bert.pooler.", "bert.encoder.layer.11.", "roberta.classifier.")
    head_params = [p for n, p in model.named_parameters() if any(n.startswith(t) for t in top_names)]
    enc_params = [p for n, p in model.named_parameters() if not any(n.startswith(t) for t in top_names)]
    head_lr = max(lr * 6.0, 2.5e-4)
    optimizer = torch.optim.AdamW(
        [
            {"params": enc_params, "lr": lr},
            {"params": head_params, "lr": head_lr},
        ],
        weight_decay=0.01,
    )
    total_steps = max(1, math.ceil(len(train_loader)) * epochs)
    scheduler = get_linear_schedule_with_warmup(optimizer, int(0.08 * total_steps), total_steps)
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    scaler = torch.amp.GradScaler("cuda") if use_fp16 else None

    def infer_probs(loader: DataLoader) -> np.ndarray:
        model.eval()
        chunks = []
        with torch.no_grad():
            for batch in loader:
                batch.pop("labels", None)
                batch = {k: v.to(device) for k, v in batch.items()}
                logits = model(**batch).logits
                probs = torch.sigmoid(logits).cpu().numpy()
                chunks.append(probs)
        return np.vstack(chunks)

    best_val_score = -1.0
    best_val_macro = -1.0
    best_state = None
    no_improve = 0

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for batch in train_loader:
            labels = batch.pop("labels").to(device)
            batch = {k: v.to(device) for k, v in batch.items()}
            optimizer.zero_grad()
            if use_fp16 and scaler is not None:
                with torch.amp.autocast("cuda"):
                    logits = model(**batch).logits
                    loss = loss_fn(logits, labels)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                logits = model(**batch).logits
                loss = loss_fn(logits, labels)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            scheduler.step()
            total_loss += float(loss.item())

        val_probs = infer_probs(val_loader)
        # Measure real ranking & probability separation on val (avoid threshold drift stopping at epoch 1)
        val_top1_acc = float(np.mean([y_val[i, int(np.argmax(val_probs[i]))] == 1 for i in range(len(val_probs))]))
        best_th_f1 = 0.0
        best_th_micro = 0.0
        for th in (0.30, 0.35, 0.40, 0.45, 0.50, 0.55):
            vp = (val_probs >= th).astype(int)
            mf1 = float(f1_score(y_val, vp, average="macro", zero_division=0))
            if mf1 > best_th_f1:
                best_th_f1 = mf1
                best_th_micro = float(f1_score(y_val, vp, average="micro", zero_division=0))
        val_macro = best_th_f1
        val_micro = best_th_micro
        val_score = 0.45 * val_top1_acc + 0.35 * val_macro + 0.20 * val_micro
        print(
            f"Epoch {epoch}/{epochs}  loss={total_loss / max(len(train_loader), 1):.4f}  "
            f"val_top1={val_top1_acc:.4f}  val_macro_f1={val_macro:.4f}  val_micro_f1={val_micro:.4f}"
        )

        # Require at least 3 warm epochs before allowing early stopping to trigger
        if val_score > best_val_score:
            best_val_score = val_score
            best_val_macro = val_macro
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        elif epoch >= 4:
            no_improve += 1
            if no_improve >= patience:
                print(f"Early stopping triggered after {epoch} epochs (patience={patience}).")
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    # Calibrate per-class thresholds strictly on validation set!
    val_probs = infer_probs(val_loader)
    per_class_thresholds = calibrate_per_class_thresholds(val_probs, y_val, classes)

    # Evaluate final best checkpoint on untouched TEST split
    test_probs = infer_probs(test_loader)
    test_preds = apply_per_class_thresholds(test_probs, per_class_thresholds, classes)
    test_macro = float(f1_score(y_test, test_preds, average="macro", zero_division=0))
    test_micro = float(f1_score(y_test, test_preds, average="micro", zero_division=0))
    test_samples = float(f1_score(y_test, test_preds, average="samples", zero_division=0))

    by_lang: dict[str, Any] = {}
    for lang in sorted({str(r.get("language")) for r in test_rows}):
        idxs = [i for i, r in enumerate(test_rows) if r.get("language") == lang]
        if idxs:
            by_lang[lang] = {
                "count": len(idxs),
                "macro_f1": round(float(f1_score(y_test[idxs], test_preds[idxs], average="macro", zero_division=0)), 4),
                "micro_f1": round(float(f1_score(y_test[idxs], test_preds[idxs], average="micro", zero_division=0)), 4),
            }

    output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)

    label_cfg = {
        "model_version": f"{model_name.split('/')[-1]}-v2.0",
        "base_model": model_name,
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "device_used": device_name,
        "use_normalized": use_normalized,
        "classes": classes,
        "display_names": display_names,
        "max_length": max_length,
        "uncertainty_threshold": 0.28,
        "per_class_thresholds": per_class_thresholds,
    }
    with open(output_dir / "label_config.json", "w", encoding="utf-8") as fh:
        json.dump(label_cfg, fh, ensure_ascii=False, indent=2)

    metrics = {
        **label_cfg,
        "best_val_macro_f1": round(best_val_macro, 4),
        "test_macro_f1": round(test_macro, 4),
        "test_micro_f1": round(test_micro, 4),
        "test_samples_f1": round(test_samples, 4),
        "by_language": by_lang,
    }
    with open(output_dir / "metrics.json", "w", encoding="utf-8") as fh:
        json.dump(metrics, fh, ensure_ascii=False, indent=2)

    if save_global_thresholds:
        with open(DEFAULT_THRESHOLDS, "w", encoding="utf-8") as fh:
            json.dump(
                {
                    "calibration_version": f"{label_cfg['model_version']}-thresholds",
                    "source": f"Per-class F1 thresholds tuned on validation split for {model_name}.",
                    "default_threshold": 0.42,
                    "uncertainty_threshold": 0.28,
                    "per_class_thresholds": per_class_thresholds,
                },
                fh,
                ensure_ascii=False,
                indent=2,
            )

    print(f"Saved checkpoint -> {output_dir}")
    print(json.dumps(metrics, indent=2))
    return metrics


def main() -> None:
    with open(DEFAULT_CONFIG, encoding="utf-8") as fh:
        cfg = json.load(fh)["primary_model"]
    parser = argparse.ArgumentParser(description="Fine-tune google/muril-base-cased for multilingual emotions.")
    parser.add_argument("--model-name", default=cfg["name"])
    parser.add_argument("--dataset", type=Path, default=ROOT / "data" / "unified_multilingual_emotions.jsonl")
    parser.add_argument("--output-dir", type=Path, default=ROOT / cfg["output_dir"])
    parser.add_argument("--epochs", type=int, default=cfg["epochs"])
    parser.add_argument("--batch-size", type=int, default=cfg["batch_size"])
    parser.add_argument("--lr", type=float, default=cfg["learning_rate"])
    parser.add_argument("--max-length", type=int, default=cfg["max_length"])
    parser.add_argument("--patience", type=int, default=cfg["early_stopping_patience"])
    parser.add_argument("--pos-weight-cap", type=float, default=cfg["pos_weight_cap"])
    parser.add_argument("--use-normalized", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    train_transformer(
        model_name=args.model_name,
        output_dir=args.output_dir,
        dataset_path=args.dataset,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        max_length=args.max_length,
        patience=args.patience,
        pos_weight_cap=args.pos_weight_cap,
        use_normalized=args.use_normalized,
        seed=args.seed,
        save_global_thresholds=True,
    )


if __name__ == "__main__":
    main()
