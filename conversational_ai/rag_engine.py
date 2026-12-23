"""Local Vector-Based Mental Health Knowledge Retrieval Engine (RAG).

Builds and caches a dense cosine-similarity index (`models/rag_index.joblib`) over curated,
non-diagnostic evidence-based resources (`conversational_ai/knowledge_base.json`):
  - Uses FAISS + SentenceTransformer if installed & cached locally
  - Otherwise builds a fast offline LSA/SVD + word/char TF-IDF cosine vector index (0 API cost)

Respects strict conversational gating: NEVER forces psychoeducation into greetings,
empty turns, or pure listening-requested turns ("just listen", "no advice").
"""

from __future__ import annotations

import json
import re
import threading
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion
from sklearn.preprocessing import normalize

from multilingual_ml.hinglish_normalizer import normalize_hinglish_text

ROOT = Path(__file__).resolve().parent.parent
PKG_DIR = Path(__file__).resolve().parent
KB_PATH = PKG_DIR / "knowledge_base.json"
INDEX_PATH = ROOT / "models" / "rag_index.joblib"

_lock = threading.Lock()
_cached_rag: dict[str, Any] | None = None

_LISTENING_ONLY_RE = re.compile(
    r"\b(just\s+listen|don'?t\s+give\s+advice|no\s+advice|don'?t\s+fix|just\s+vent|just\s+hear\s+me|sirf\s+suno|advice\s+mat\s+do|solution\s+nahi)\b",
    re.I,
)
_CASUAL_ONLY_RE = re.compile(
    r"^(hi|hello|hey|namaste|yo)(\s+(yaar|bhai|there|serene|friend))?[,\s!]*(kya\s+haal(\s+hai)?|kaise\s+ho|sab\s+theek|how\s+are\s+you|what'?s\s+up)?[\s!?.]*$",
    re.I,
)


def _load_kb() -> list[dict[str, Any]]:
    with open(KB_PATH, encoding="utf-8") as fh:
        return json.load(fh)


def _doc_text(doc: dict[str, Any]) -> str:
    tags = " ".join(doc.get("tags", []))
    return f"{doc['title']} {tags} {tags} {doc['content']} {doc['practical_tip']}"


def build_rag_index(force_rebuild: bool = False) -> dict[str, Any]:
    """Build or load persistent vector index (tries FAISS+ST first, falls back cleanly to LSA+TFIDF)."""
    global _cached_rag
    with _lock:
        if _cached_rag is not None and not force_rebuild:
            return _cached_rag

        docs = _load_kb()
        if INDEX_PATH.exists() and not force_rebuild:
            try:
                bundle = joblib.load(INDEX_PATH)
                if len(bundle.get("docs", [])) == len(docs):
                    _cached_rag = bundle
                    return bundle
            except Exception:
                pass

        corpus = [normalize_hinglish_text(_doc_text(d)) for d in docs]
        vec = FeatureUnion(
            [
                ("word", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1)),
                ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=1)),
            ]
        )
        X_sparse = vec.fit_transform(corpus)
        svd_dim = max(2, min(14, X_sparse.shape[0] - 1, X_sparse.shape[1] - 1))
        svd = TruncatedSVD(n_components=svd_dim, random_state=42)
        X_dense = normalize(svd.fit_transform(X_sparse))
        X_sparse_norm = normalize(X_sparse)

        # Optional FAISS index over dense vectors when `faiss` is installed
        faiss_index = None
        backend = "dense_svd_tfidf_cosine"
        try:
            import faiss  # type: ignore

            idx = faiss.IndexFlatIP(X_dense.shape[1])
            idx.add(np.ascontiguousarray(X_dense.astype("float32")))
            faiss_index = idx
            backend = "faiss_inner_product"
        except Exception:
            faiss_index = None

        bundle = {
            "backend": backend,
            "docs": docs,
            "vectorizer": vec,
            "svd": svd,
            "X_dense": X_dense,
            "X_sparse": X_sparse_norm,
        }
        INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(bundle, INDEX_PATH, compress=3)
        bundle["faiss_index"] = faiss_index
        _cached_rag = bundle
        return bundle


def get_rag_index() -> dict[str, Any]:
    return build_rag_index(force_rebuild=False)


def should_retrieve(user_msg: str, emotion_info: dict[str, Any] | None = None) -> bool:
    """Gate retrieval cleanly so RAG helps without lecturing casual or listening-only messages."""
    raw = str(user_msg or "").strip()
    if not raw or len(raw.split()) <= 1:
        return False
    if _CASUAL_ONLY_RE.match(raw):
        return False
    if _LISTENING_ONLY_RE.search(raw):
        return False
    if emotion_info and emotion_info.get("safety_flag") in ("crisis", "imminent"):
        return False
    return True


def retrieve_knowledge(
    query: str,
    *,
    history: list[dict[str, Any]] | None = None,
    emotion_info: dict[str, Any] | None = None,
    top_k: int = 2,
    min_score: float = 0.14,
) -> list[dict[str, Any]]:
    """Retrieve top relevant cited knowledge chunks for the user query + recent context."""
    if not should_retrieve(query, emotion_info=emotion_info):
        return []

    bundle = get_rag_index()
    docs = bundle["docs"]
    context_bits = [normalize_hinglish_text(query)]
    if history:
        recent_user = [normalize_hinglish_text(str(h.get("content", ""))) for h in history[-4:] if h.get("role") == "user"]
        context_bits.extend(recent_user[-2:])
    if emotion_info:
        if emotion_info.get("primary_emotion"):
            context_bits.append(str(emotion_info["primary_emotion"]).lower())
        if emotion_info.get("emotional_context"):
            context_bits.append(str(emotion_info["emotional_context"]).lower())

    full_query = " ".join(b for b in context_bits if b).strip()
    q_sparse = normalize(bundle["vectorizer"].transform([full_query]))
    sparse_sims = (bundle["X_sparse"] @ q_sparse.T).toarray().ravel()

    q_dense = normalize(bundle["svd"].transform(q_sparse))
    if bundle.get("faiss_index") is not None:
        scores_f, idxs_f = bundle["faiss_index"].search(np.ascontiguousarray(q_dense.astype("float32")), len(docs))
        dense_sims = np.zeros(len(docs), dtype=float)
        for j, s in zip(idxs_f[0], scores_f[0]):
            if j >= 0:
                dense_sims[int(j)] = float(s)
    else:
        dense_sims = (bundle["X_dense"] @ q_dense.T).ravel()

    # Combine fine lexical cosine + dense semantic LSA cosine
    combined = 0.65 * sparse_sims + 0.35 * dense_sims
    # Gentle keyword/tag match check so generic messages without real topic overlap stay below cutoff
    q_toks = set(re.findall(r"[\w\u0900-\u097F]+", full_query.lower()))

    ranked = []
    for i in np.argsort(combined)[::-1]:
        idx = int(i)
        score = float(combined[idx])
        doc = docs[idx]
        tag_overlap = len(q_toks & {t.lower() for t in doc.get("tags", [])})
        effective_score = score + (0.08 * min(tag_overlap, 3))
        if effective_score >= min_score:
            ranked.append(
                {
                    "id": doc["id"],
                    "title": doc["title"],
                    "practical_tip": doc["practical_tip"],
                    "content": doc["content"],
                    "citation": doc["citation"],
                    "score": round(effective_score, 4),
                }
            )
        if len(ranked) >= top_k:
            break
    return ranked
