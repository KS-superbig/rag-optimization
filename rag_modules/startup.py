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

    这里直接使用你本地已经存在的模型缓存目录，不再做复杂推断。
    """
    from importlib import import_module
    import os, json, time
    from pathlib import Path

    # region agent log（精简版，仅记录一次入口和错误，便于调试）
    try:
        with open(r"d:\cs\sx pr\all-in-rag\.cursor\debug.log", "a", encoding="utf-8") as f:
            f.write(json.dumps({
                "sessionId": "debug-session",
                "runId": "pre-fix",
                "hypothesisId": "H1",
                "location": "rag_modules.startup.load_cross_encoder:entry",
                "message": "enter load_cross_encoder",
                "data": {
                    "model_name": model_name,
                },
                "timestamp": int(time.time() * 1000),
            }) + "\n")
    except Exception:
        pass
    # endregion

    device = "cuda" if _is_cuda_available() else "cpu"
    try:
        CrossEncoder = import_module("sentence_transformers").CrossEncoder  # type: ignore[attr-defined]
    except Exception as e:  # pragma: no cover
        logger.warning("sentence-transformers not installed, Cross-Encoder disabled: %s", e)
        return None, device

    # 直接基于当前项目结构构造本地模型路径：
    # D:\cs\sx pr\all-in-rag\code\C8\venv\huggingface_cache\hub\models--BAAI--bge-reranker-v2-m3\snapshots\<hash>
    project_root = Path(__file__).resolve().parents[1]  # 指向 code/C8
    models_root = project_root / "venv" / "huggingface_cache" / "hub" / f"models--{model_name.replace('/', '--')}"
    snapshots_dir = models_root / "snapshots"

    if not snapshots_dir.is_dir():
        err = f"本地模型目录不存在: {snapshots_dir}"
        logger.error(err)
        # 简单记录到 debug.log，方便你本地排查
        try:
            with open(r"d:\cs\sx pr\all-in-rag\.cursor\debug.log", "a", encoding="utf-8") as f:
                f.write(json.dumps({
                    "sessionId": "debug-session",
                    "runId": "pre-fix",
                    "hypothesisId": "H3",
                    "location": "rag_modules.startup.load_cross_encoder:missing_dir",
                    "message": "snapshots dir missing",
                    "data": {
                        "snapshots_dir": str(snapshots_dir),
                    },
                    "timestamp": int(time.time() * 1000),
                }) + "\n")
        except Exception:
            pass
        return None, device

    candidates = [p for p in snapshots_dir.iterdir() if p.is_dir()]
    if not candidates:
        logger.error("本地模型 snapshots 目录为空: %s", snapshots_dir)
        return None, device

    # 选最近修改的 snapshot 目录
    candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    local_model_or_path = str(candidates[0])

    # 显式开启 HF Hub 离线模式，防止对 huggingface.co 的任何网络请求
    if not os.getenv("HF_HUB_OFFLINE"):
        os.environ["HF_HUB_OFFLINE"] = "1"

    try:
        logger.info(
            "正在加载本地 Cross-Encoder 模型: %s (device=%s, local_files_only=%s)",
            local_model_or_path,
            device,
            True,
        )
        model = CrossEncoder(
            local_model_or_path,
            device=device,
            local_files_only=True,
        )
        logger.info("✅ 本地 Cross-Encoder 模型加载完成")
        return model, device
    except Exception as e:
        logger.error("加载本地 Cross-Encoder 失败，将禁用重排: %s", e)
        try:
            with open(r"d:\cs\sx pr\all-in-rag\.cursor\debug.log", "a", encoding="utf-8") as f:
                f.write(json.dumps({
                    "sessionId": "debug-session",
                    "runId": "pre-fix",
                    "hypothesisId": "H3",
                    "location": "rag_modules.startup.load_cross_encoder:exception",
                    "message": "cross encoder load failed",
                    "data": {
                        "error": str(e),
                        "resolved_model_path": local_model_or_path,
                        "device": device,
                    },
                    "timestamp": int(time.time() * 1000),
                }) + "\n")
        except Exception:
            pass
        return None, device
