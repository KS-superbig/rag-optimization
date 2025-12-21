"""Shared startup utilities for singleton resources (embedder, vector store, reranker)."""
from __future__ import annotations

import logging
from functools import lru_cache

logger = logging.getLogger(__name__)

# ------------------------- Cross-Encoder -------------------------

def _is_cuda_available() -> bool:
    try:
        import torch
        return torch.cuda.is_available()
    except ImportError:
        return False


@lru_cache(maxsize=1)
def load_cross_encoder(model_name: str = "BAAI/bge-reranker-v2-m3"):
    """Load Cross-Encoder model exactly **once** per process.

    Returns (model_or_None, device_str).  If GPU unavailable the function logs and returns (None, "cpu")."""
    from importlib import import_module

    device = "cuda" if _is_cuda_available() else "cpu"
    try:
        CrossEncoder = import_module("sentence_transformers").CrossEncoder  # type: ignore[attr-defined]
    except Exception as e:  # pragma: no cover
        logger.warning("sentence-transformers not installed, Cross-Encoder disabled: %s", e)
        return None, device

    try:
        logger.info("正在加载 Cross-Encoder 模型: %s (device=%s)", model_name, device)
        model = CrossEncoder(model_name, device=device)
        logger.info("✅ Cross-Encoder 模型加载完成")
        return model, device
    except Exception as e:
        logger.error("加载 Cross-Encoder 失败，将禁用重排: %s", e)
        return None, device
