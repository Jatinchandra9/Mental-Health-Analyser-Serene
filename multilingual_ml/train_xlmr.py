"""Optional benchmark fine-tuning for `FacebookAI/xlm-roberta-base` on identical dataset splits.

Reuses the exact same training loop, loss, class weights, early stopping, and per-class validation
threshold calibration as `train_muril.py` so comparisons against MuRIL and DistilRoBERTa are strictly fair.

Usage:
  python3 multilingual_ml/train_xlmr.py \
      --dataset data/unified_multilingual_emotions.jsonl \
      --epochs 5 --batch-size 16 --lr 2e-5
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from multilingual_ml.train_muril import DEFAULT_CONFIG, train_transformer  # noqa: E402


def main() -> None:
    with open(DEFAULT_CONFIG, encoding="utf-8") as fh:
        cfg = json.load(fh)["benchmark_model"]
    parser = argparse.ArgumentParser(description="Fine-tune FacebookAI/xlm-roberta-base benchmark.")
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
        save_global_thresholds=False,
    )


if __name__ == "__main__":
    main()
