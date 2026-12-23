"""Serene Conversational AI package: Vector RAG, Datasets, Qwen3-1.7B LoRA Training & Inference."""

from conversational_ai.dialogue_manager import run_conversational_turn
from conversational_ai.inference import generate_mental_health_response, summarize_older_turns
from conversational_ai.rag_engine import get_rag_index, retrieve_knowledge

__all__ = [
    "generate_mental_health_response",
    "get_rag_index",
    "retrieve_knowledge",
    "run_conversational_turn",
    "summarize_older_turns",
]
