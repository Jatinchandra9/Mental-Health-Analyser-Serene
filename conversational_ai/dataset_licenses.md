# Dataset Sources, Licenses & Privacy Review

Before fine-tuning any model or commercializing Serene, review the license and data-hygiene constraints of each dataset:

| Dataset | Source | Approximate Size | License / Usage Terms | Quality & Privacy Notes |
|---|---|---|---|---|
| **EmoHi-58K** | [Kaggle `emohi58k`](https://www.kaggle.com/datasets/debadityashome/emohi58k-finegrained-hindi-emotion-datatext) | ~58,000 Hindi rows (28 emotions) | Verify exact Kaggle page license before redistribution | Adapted from GoEmotions; check machine-translation artifacts and label noise (`--inspect-only`). |
| **GoEmotions** | [Google Research GitHub](https://github.com/google-research/google-research/tree/master/goemotions) | ~58,000 English Reddit comments (27 emotions + Neutral) | **Apache-2.0** | Crowdsourced Reddit text (not clinical notes); map ambiguous labels (`curiosity`, `realization`) carefully or exclude. |
| **HinEmo-9** | [Zenodo 22041925](https://zenodo.org/records/22041925) | EN / HI / Hinglish emotion dataset | Verify Zenodo record license upon download | Useful cross-lingual benchmark and Hinglish supplement. |
| **EmpatheticDialogues** | [HF `facebook/empathetic_dialogues`](https://huggingface.co/datasets/facebook/empathetic_dialogues) | ~24,850 multi-turn empathetic chats | **CC BY-NC 4.0 (Non-Commercial)** | Research/educational empathetic grounding only. **Cannot be used directly in commercial fine-tuning without separate permission.** |
| **ESConv** | [HF `thu-coai/esconv`](https://huggingface.co/datasets/thu-coai/esconv) | ~1,300 long emotional support conversations | **CC BY-NC 4.0 (Non-Commercial)** | Includes emotional support strategies (`Question`, `Affirmation`, `Self-disclosure`, `Providing Suggestions`). Filter short/low-quality supporter turns before training. |
| **CounselChat** | [HF `loaiabdalslam/counselchat`](https://huggingface.co/datasets/loaiabdalslam/counselchat) | ~2,100+ counseling Q&A rows | Check original dataset & contributor terms | Some public Q&A replies vary in clinical quality or include outdated/overconfident claims. **Never train blindly on raw rows**; filter PII, medication dosing, and diagnosis-like claims first. |
| **Serene Curated Dataset** | Local `data/multilingual_emotion_dataset.jsonl` & `data/conversational_sft_dataset.jsonl` | 714 emotion rows + curated SFT dialogues | Project-owned (created for Serene) | Cleanly grouped across English, Hinglish, Roman Hindi, and Devanagari Hindi with explicit safety & non-diagnostic annotations. |

## Recommended Stage-by-Stage Training Order
1. **Hindi/Hinglish Emotion Classifier:** `google/muril-base-cased` (and optional `FacebookAI/xlm-roberta-base` benchmark) on EmoHi-58K + HinEmo-9 + Serene curated parallel groups.
2. **General English Emotion Coverage:** Add GoEmotions (Apache-2.0) to broaden multi-label coverage and calibration.
3. **Empathetic Conversational Base (Non-Commercial Research):** EmpatheticDialogues + filtered ESConv + reviewed CounselChat Q&A.
4. **Hinglish / Multi-turn / Safety Conversational Fine-Tuning:** `Qwen/Qwen3-1.7B` (Apache-2.0, `enable_thinking=False`) with LoRA on formatted, deduplicated, leak-free ChatML dialogues (`models/serene_qwen3_lora`).
5. **Grounded Knowledge (RAG):** Curated non-diagnostic psychoeducation (`conversational_ai/knowledge_base.json`) indexed locally with cosine similarity + APA/WHO/NIMH/Tele-MANAS citations.
6. **Crisis & Clinical Boundary Guard:** Separate contextual safety layer (`app/ai/safety.py`), never replaced by base LLM weights alone.
