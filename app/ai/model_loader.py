"""Loader and registry for trained ML model artifacts with graceful missing-file handling."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib


class ModelFilesMissingError(FileNotFoundError):
    """Raised when required joblib/metrics artifacts are not found on disk."""


@dataclass
class ModelRegistry:
    """Container holding loaded DASS-42 and DepSeverity model bundles."""

    dass_bundle: dict[str, Any]
    text_bundle: dict[str, Any]
    metrics: dict[str, Any]

    @property
    def stage_order(self) -> list[str]:
        return self.dass_bundle["stage_order"]

    @property
    def cutoffs(self) -> dict[str, list[tuple[int, str]]]:
        return self.dass_bundle["cutoffs"]

    @property
    def dass21_items(self) -> list[int]:
        return self.dass_bundle["dass21_items"]

    @property
    def item_texts(self) -> dict[int, str]:
        return self.dass_bundle["item_texts"]

    @property
    def subscale_items_21(self) -> dict[str, list[int]]:
        return self.dass_bundle["subscale_items_21"]

    @property
    def text_stages(self) -> list[str]:
        return self.text_bundle["stages"]


def load_models(models_dir: Path) -> ModelRegistry:
    """Load trained joblib bundles and metrics JSON once from disk."""
    dass_path = models_dir / "dass_models.joblib"
    text_path = models_dir / "text_models.joblib"
    metrics_path = models_dir / "metrics.json"
    missing = [p.name for p in (dass_path, text_path, metrics_path) if not p.exists()]
    if missing:
        raise ModelFilesMissingError(
            f"Missing model artifact(s) in {models_dir}: {', '.join(missing)}. "
            "Run `python3 train_models.py` to generate them."
        )
    dass_bundle = joblib.load(dass_path)
    text_bundle = joblib.load(text_path)
    with open(metrics_path, encoding="utf-8") as handle:
        metrics = json.load(handle)
    return ModelRegistry(dass_bundle=dass_bundle, text_bundle=text_bundle, metrics=metrics)
