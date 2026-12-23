"""LoRA fine-tuning pipeline for `Qwen/Qwen3-1.7B` (MacBook Air M4 16GB MPS & CPU compatible).

Target model:
  Qwen/Qwen3-1.7B (Apache-2.0 license, native hybrid thinking switch `enable_thinking=False`)

Memory-safe defaults for 16 GB unified memory:
  - Uses Apple Silicon MPS with `torch.bfloat16` (or `float16` fallback), CUDA `bfloat16`, or CPU `float32`
  - Gradient checkpointing + `use_cache=False`, `batch_size=1`, `grad_accum=8`, `max_seq_len=512`
  - Masks prompt + empty `<think>` tokens (`-100`) so loss trains strictly on empathetic assistant replies
  - Computes real held-out test loss & perplexity after training and prevents silent `0.0`-loss failures

Usage:
  python3 conversational_ai/train_lora.py --smoke-test
  python3 conversational_ai/train_lora.py --model-name Qwen/Qwen3-1.7B --epochs 2 --max-train-samples 160 --max-val-samples 32
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from conversational_ai.inference import _resolve_local_hf_snapshot, load_qwen3_base_and_tokenizer, select_device  # noqa: E402

DEFAULT_DATASET = ROOT / "data" / "conversational_sft_dataset.jsonl"
DEFAULT_OUT = ROOT / "models" / "serene_qwen3_lora"
SMOKE_OUT = ROOT / "models" / "serene_lora_smoke"


class LoRALinear(nn.Module):
    """Lightweight rank-decomposed LoRA adapter wrapping frozen `nn.Linear` (or HF `Conv1D`)."""

    def __init__(self, base: nn.Module, r: int = 8, alpha: int = 16, dropout: float = 0.05):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        if isinstance(base, nn.Linear):
            in_f, out_f = base.in_features, base.out_features
        else:
            in_f, out_f = base.weight.shape[0], base.weight.shape[1]
        self.r = r
        self.scaling = alpha / max(r, 1)
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        dtype = base.weight.dtype
        dev = base.weight.device
        self.lora_A = nn.Parameter(torch.randn(r, in_f, dtype=dtype, device=dev) * 0.02)
        self.lora_B = nn.Parameter(torch.zeros(out_f, r, dtype=dtype, device=dev))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        delta = (self.drop(x) @ self.lora_A.t()) @ self.lora_B.t()
        return out + delta * self.scaling


def inject_pytorch_lora(model: nn.Module, target_suffixes: tuple[str, ...], r: int = 8, alpha: int = 16) -> int:
    """Freeze base parameters and inject `LoRALinear` on matching Linear / Conv1D projections."""
    for p in model.parameters():
        p.requires_grad = False
    replaced = 0
    for name, module in list(model.named_modules()):
        is_proj = isinstance(module, nn.Linear) or module.__class__.__name__ == "Conv1D"
        if is_proj and any(name.endswith(sfx) for sfx in target_suffixes):
            parent_name, attr = name.rsplit(".", 1) if "." in name else ("", name)
            parent = model.get_submodule(parent_name) if parent_name else model
            setattr(parent, attr, LoRALinear(module, r=r, alpha=alpha))
            replaced += 1
    return replaced


def save_pytorch_lora_adapter(model: nn.Module, out_dir: Path, meta: dict[str, Any]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    adapter_state = {
        k: v.detach().cpu()
        for k, v in model.state_dict().items()
        if "lora_A" in k or "lora_B" in k
    }
    torch.save(adapter_state, out_dir / "adapter_weights.pt")
    with open(out_dir / "lora_config.json", "w", encoding="utf-8") as fh:
        json.dump(meta, fh, ensure_ascii=False, indent=2)


def load_sft_records(path: Path, split: str = "train") -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as fh:
        rows = [json.loads(line) for line in fh if line.strip()]
    return [r for r in rows if r.get("split", "train") == split]


def render_qwen_chatml(messages: list[dict[str, str]], tokenizer=None) -> tuple[str, str]:
    """Render prompt + full sequence using Qwen3 template (`enable_thinking=False`) or ChatML fallback."""
    prompt_msgs = [m for m in messages[:-1]]
    target_txt = str(messages[-1]["content"])
    if tokenizer is not None and hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
        try:
            prompt_str = tokenizer.apply_chat_template(
                prompt_msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
            full_str = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=False, enable_thinking=False
            )
            return prompt_str, full_str
        except TypeError:
            prompt_str = tokenizer.apply_chat_template(prompt_msgs, tokenize=False, add_generation_prompt=True)
            full_str = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
            return prompt_str, full_str

    def fmt(msgs: list[dict[str, str]]) -> str:
        return "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in msgs)

    prompt_str = fmt(prompt_msgs) + "<|im_start|>assistant\n"
    full_str = prompt_str + target_txt + "<|im_end|>\n"
    return prompt_str, full_str


def _tokenize_sft_rows(rows: list[dict[str, Any]], tokenizer: Any, max_seq_len: int) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Tokenize conversations cleanly, masking prompt tokens with -100 while verifying target reply fits."""
    items: list[tuple[torch.Tensor, torch.Tensor]] = []
    for r in rows:
        prompt_str, full_str = render_qwen_chatml(r["messages"], tokenizer=tokenizer)
        p_ids = tokenizer(prompt_str, truncation=True, max_length=max_seq_len, add_special_tokens=False)["input_ids"]
        f_ids = tokenizer(full_str, truncation=True, max_length=max_seq_len, add_special_tokens=False)["input_ids"]
        cut = min(len(p_ids), len(f_ids))
        labels = [-100] * cut + f_ids[cut:]
        # Require at least 4 supervised assistant tokens so no sample trains on empty target
        if sum(1 for x in labels if x != -100) >= 4:
            items.append((torch.tensor([f_ids], dtype=torch.long), torch.tensor([labels], dtype=torch.long)))
    return items


def _eval_loss(model: nn.Module, items: list[tuple[torch.Tensor, torch.Tensor]], device: torch.device) -> float:
    model.eval()
    total = 0.0
    with torch.no_grad():
        for input_ids, labels in items:
            total += float(model(input_ids=input_ids.to(device), labels=labels.to(device)).loss.item())
    return total / max(len(items), 1)


def _select_balanced_subset(rows: list[dict[str, Any]], limit: int | None, curated_oversample: int) -> list[dict[str, Any]]:
    """Keep diverse Hinglish/Hindi/English curated turns interleaved with clean conversational ESConv rows."""
    curated = [r for r in rows if str(r.get("source_dataset", "")).startswith("serene_curated")]
    external = [r for r in rows if not str(r.get("source_dataset", "")).startswith("serene_curated")]
    balanced = curated * max(1, curated_oversample)
    if limit is None:
        balanced.extend(external)
        return balanced
    rem = max(0, limit - len(balanced))
    # Prefer genuinely conversational ESConv exchanges (skip formal third-person CounselChat essays when capping small SFT)
    es = [r for r in external if "esconv" in str(r.get("source_dataset", ""))]
    ed = [r for r in external if "empathetic" in str(r.get("source_dataset", ""))]
    cc = [r for r in external if "counselchat" in str(r.get("source_dataset", "")) and len(str(r.get("assistant_response", ""))) <= 320]
    conv_pool: list[dict[str, Any]] = []
    i = 0
    while len(conv_pool) < rem and (i < len(es) or i < len(ed) or i < len(cc)):
        if i < len(es) and len(conv_pool) < rem:
            conv_pool.append(es[i])
        if i < len(ed) and len(conv_pool) < rem:
            conv_pool.append(ed[i])
        if i % 3 == 0 and (i // 3) < len(cc) and len(conv_pool) < rem:
            conv_pool.append(cc[i // 3])
        i += 1
    combined = balanced + conv_pool
    rng = random.Random(42)
    rng.shuffle(combined)
    return combined


def run_smoke_test(dataset_path: Path, out_dir: Path) -> dict[str, Any]:
    """Verify end-to-end tokenization, LoRA injection, decreasing loss, checkpoint save & inference."""
    os.environ["HF_HUB_OFFLINE"] = "1"
    from transformers import AutoTokenizer, GPT2Config, GPT2LMHeadModel

    t0 = time.perf_counter()
    torch.manual_seed(42)
    rows = load_sft_records(dataset_path, split="train")[:6]
    assert len(rows) >= 4, "Need at least 4 SFT training rows for smoke test."

    local_tok_dir = ROOT / "models" / "muril_emotion"
    base_id = str(local_tok_dir) if (local_tok_dir / "tokenizer.json").exists() else "google/muril-base-cased"
    tokenizer = AutoTokenizer.from_pretrained(base_id, local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token or tokenizer.cls_token or "[PAD]"

    cfg = GPT2Config(
        vocab_size=tokenizer.vocab_size,
        n_positions=512,
        n_embd=192,
        n_layer=2,
        n_head=4,
        bos_token_id=tokenizer.cls_token_id or 1,
        eos_token_id=tokenizer.sep_token_id or 2,
        pad_token_id=tokenizer.pad_token_id or 0,
    )
    model = GPT2LMHeadModel(cfg)
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_dir)
    replaced = inject_pytorch_lora(model, target_suffixes=("c_attn", "c_proj"), r=8, alpha=16)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert replaced > 0 and 0 < trainable_params < total_params

    encoded_batches = _tokenize_sft_rows(rows, tokenizer=tokenizer, max_seq_len=384)
    assert len(encoded_batches) >= 4, "Smoke test batches became empty after masking."

    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=5e-3)
    losses: list[float] = []
    model.train()
    for _step in range(8):
        epoch_loss = 0.0
        for input_ids, labels in encoded_batches:
            optimizer.zero_grad()
            loss = model(input_ids=input_ids, labels=labels).loss
            loss.backward()
            optimizer.step()
            epoch_loss += float(loss.item())
        losses.append(round(epoch_loss / len(encoded_batches), 4))

    assert losses[-1] < losses[0], f"Expected LoRA smoke loss to decrease: {losses}"

    meta = {
        "mode": "smoke_test_offline_lora",
        "tokenizer_source": base_id,
        "target_production_model": "Qwen/Qwen3-1.7B",
        "lora_r": 8,
        "lora_alpha": 16,
        "replaced_layers": replaced,
        "total_params": total_params,
        "trainable_params": trainable_params,
        "trainable_pct": round(100.0 * trainable_params / total_params, 2),
        "step_losses": losses,
        "trained_at": datetime.now(timezone.utc).isoformat(),
    }
    save_pytorch_lora_adapter(model, out_dir, meta)

    reloaded = GPT2LMHeadModel.from_pretrained(out_dir)
    inject_pytorch_lora(reloaded, target_suffixes=("c_attn", "c_proj"), r=8, alpha=16)
    reloaded_adapter = torch.load(out_dir / "adapter_weights.pt", map_location="cpu", weights_only=True)
    reloaded.load_state_dict(reloaded_adapter, strict=False)
    reloaded.eval()
    test_ids = tokenizer("hi mera name jatin or mai bhot parashan hu", return_tensors="pt")["input_ids"]
    with torch.no_grad():
        gen_out = reloaded.generate(test_ids, max_new_tokens=12, do_sample=False, pad_token_id=tokenizer.pad_token_id)

    elapsed = round(time.perf_counter() - t0, 2)
    report = {
        **meta,
        "elapsed_seconds": elapsed,
        "generated_token_count": int(gen_out.shape[1]),
        "checkpoint_dir": str(out_dir.relative_to(ROOT)),
    }
    with open(out_dir / "smoke_report.json", "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    print(f"LoRA Smoke Test PASS ({elapsed}s): loss {losses[0]:.4f} -> {losses[-1]:.4f} | trainable={trainable_params:,}/{total_params:,} ({meta['trainable_pct']}%)")
    return report


def run_qwen_lora_training(
    *,
    model_name: str,
    dataset_path: Path,
    out_dir: Path,
    epochs: int,
    lr: float,
    max_seq_len: int,
    grad_accum: int,
    lora_r: int,
    lora_alpha: int,
    max_train_samples: int | None,
    max_val_samples: int | None,
    curated_oversample: int,
) -> dict[str, Any]:
    """Fine-tune `Qwen/Qwen3-1.7B` with LoRA on MPS / CUDA / CPU and measure test perplexity."""
    from transformers import get_cosine_schedule_with_warmup

    t0 = time.perf_counter()
    device, dev_name = select_device()
    dtype = torch.bfloat16 if dev_name in ("mps", "cuda") else torch.float32
    src, is_local = _resolve_local_hf_snapshot(model_name)
    local_only = is_local or (os.getenv("HF_HUB_OFFLINE") == "1")
    print(f"Loading {model_name} (local_only={local_only}) on device={dev_name} dtype={dtype}...")

    model, tokenizer = load_qwen3_base_and_tokenizer(src, dtype=dtype, local_only=local_only)
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
    model.config.use_cache = False

    train_rows = _select_balanced_subset(load_sft_records(dataset_path, split="train"), max_train_samples, curated_oversample)
    val_rows = _select_balanced_subset(load_sft_records(dataset_path, split="val"), max_val_samples, 1)
    test_rows = _select_balanced_subset(load_sft_records(dataset_path, split="test"), max_val_samples, 1)

    train_items = _tokenize_sft_rows(train_rows, tokenizer=tokenizer, max_seq_len=max_seq_len)
    val_items = _tokenize_sft_rows(val_rows, tokenizer=tokenizer, max_seq_len=max_seq_len)
    test_items = _tokenize_sft_rows(test_rows, tokenizer=tokenizer, max_seq_len=max_seq_len)
    if not train_items or not val_items:
        raise RuntimeError(
            f"Empty tokenized SFT set (train={len(train_items)}, val={len(val_items)}). "
            f"Increase --max-seq-len (currently {max_seq_len}) or verify dataset formatting."
        )
    print(f"Tokenized SFT items: train={len(train_items)}, val={len(val_items)}, test={len(test_items)}")

    # Compute baseline test loss BEFORE LoRA updates
    model.to(device)
    base_test_loss = _eval_loss(model, test_items, device) if test_items else None

    used_peft = False
    try:
        from peft import LoraConfig, TaskType, get_peft_model

        lora_cfg = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=0.05,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        )
        model = get_peft_model(model, lora_cfg)
        used_peft = True
    except ImportError:
        inject_pytorch_lora(model, target_suffixes=("q_proj", "k_proj", "v_proj", "o_proj"), r=lora_r, alpha=lora_alpha)

    model.to(device)
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"LoRA trainable params: {trainable_params:,} / {total_params:,} ({100.0 * trainable_params / total_params:.2f}%)")

    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)
    total_updates = max(1, math.ceil(len(train_items) / grad_accum) * epochs)
    scheduler = get_cosine_schedule_with_warmup(optimizer, max(1, int(0.1 * total_updates)), total_updates)

    best_val_loss = float("inf")
    history: list[dict[str, Any]] = []

    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()
        epoch_items = list(train_items)
        random.Random(42 + epoch).shuffle(epoch_items)
        tr_loss = 0.0
        for step_idx, (input_ids, labels) in enumerate(epoch_items, start=1):
            loss = model(input_ids=input_ids.to(device), labels=labels.to(device)).loss / grad_accum
            loss.backward()
            tr_loss += float(loss.item()) * grad_accum
            if step_idx % grad_accum == 0 or step_idx == len(train_items):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
            if step_idx % 20 == 0 or step_idx == len(train_items):
                print(
                    f"  [Epoch {epoch}/{epochs}] step {step_idx}/{len(train_items)}  "
                    f"running_loss={tr_loss / step_idx:.4f}  elapsed={time.perf_counter() - t0:.1f}s",
                    flush=True,
                )

        if dev_name == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
            torch.mps.empty_cache()

        avg_tr = tr_loss / len(train_items)
        avg_val = _eval_loss(model, val_items, device)
        print(f"Epoch {epoch}/{epochs}  train_loss={avg_tr:.4f}  val_loss={avg_val:.4f}  val_ppl={math.exp(min(avg_val, 20)):.2f}")
        history.append(
            {
                "epoch": epoch,
                "train_loss": round(avg_tr, 4),
                "val_loss": round(avg_val, 4),
                "val_perplexity": round(math.exp(min(avg_val, 20)), 3),
            }
        )
        if avg_val <= best_val_loss:
            best_val_loss = avg_val
            out_dir.mkdir(parents=True, exist_ok=True)
            tokenizer.save_pretrained(out_dir)
            save_cfg = copy.deepcopy(model.config)
            save_cfg.tie_word_embeddings = False
            save_cfg.use_cache = True
            save_cfg.save_pretrained(out_dir)
            if used_peft:
                model.save_pretrained(out_dir)
            else:
                save_pytorch_lora_adapter(
                    model,
                    out_dir,
                    {"base_model": model_name, "r": lora_r, "alpha": lora_alpha, "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"]},
                )

    finetuned_test_loss = _eval_loss(model, test_items, device) if test_items else None
    elapsed = round(time.perf_counter() - t0, 1)
    summary = {
        "model_name": model_name,
        "used_peft": used_peft,
        "device": dev_name,
        "dtype": str(dtype),
        "lora_r": lora_r,
        "lora_alpha": lora_alpha,
        "max_seq_len": max_seq_len,
        "train_items": len(train_items),
        "val_items": len(val_items),
        "test_items": len(test_items),
        "total_params": total_params,
        "trainable_params": trainable_params,
        "best_val_loss": round(best_val_loss, 4),
        "base_test_loss": round(base_test_loss, 4) if base_test_loss is not None else None,
        "base_test_perplexity": round(math.exp(min(base_test_loss, 20)), 3) if base_test_loss is not None else None,
        "finetuned_test_loss": round(finetuned_test_loss, 4) if finetuned_test_loss is not None else None,
        "finetuned_test_perplexity": round(math.exp(min(finetuned_test_loss, 20)), 3) if finetuned_test_loss is not None else None,
        "elapsed_seconds": elapsed,
        "history": history,
        "trained_at": datetime.now(timezone.utc).isoformat(),
    }
    with open(out_dir / "training_metrics.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    print(f"Saved Qwen3-1.7B LoRA adapter -> {out_dir} ({elapsed}s)")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune Qwen/Qwen3-1.7B with LoRA.")
    parser.add_argument("--smoke-test", action="store_true", help="Run offline end-to-end LoRA training & checkpoint smoke test.")
    parser.add_argument("--model-name", default="Qwen/Qwen3-1.7B")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=6e-5)
    parser.add_argument("--max-seq-len", type=int, default=448)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lora-r", type=int, default=8)
    parser.add_argument("--lora-alpha", type=int, default=16)
    parser.add_argument("--max-train-samples", type=int, default=140)
    parser.add_argument("--max-val-samples", type=int, default=24)
    parser.add_argument("--curated-oversample", type=int, default=2)
    args = parser.parse_args()

    if args.smoke_test:
        run_smoke_test(args.dataset, SMOKE_OUT)
    else:
        run_qwen_lora_training(
            model_name=args.model_name,
            dataset_path=args.dataset,
            out_dir=args.out_dir,
            epochs=args.epochs,
            lr=args.lr,
            max_seq_len=args.max_seq_len,
            grad_accum=args.grad_accum,
            lora_r=args.lora_r,
            lora_alpha=args.lora_alpha,
            max_train_samples=args.max_train_samples if args.max_train_samples > 0 else None,
            max_val_samples=args.max_val_samples if args.max_val_samples > 0 else None,
            curated_oversample=args.curated_oversample,
        )


if __name__ == "__main__":
    main()
