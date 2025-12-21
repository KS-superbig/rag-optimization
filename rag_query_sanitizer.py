"""A lightweight query sanitizer for the cooking RAG system.

This module implements the specification described in the new RAG Tool
System Prompt.  The public function `sanitize_query` can be used prior to any
retrieval invocation to filter out queries that are too short or contain no
useful cooking keywords.

Usage
-----
from rag_query_sanitizer import sanitize_query

clean_query = sanitize_query(raw_query)
if clean_query == "INVALID_QUERY":
    # Short-circuit retrieval
    return RAGResult(answer="未检索到有用信息", sources=[])
"""
from __future__ import annotations

import re

# polite leading phrases that should be removed – extend as necessary
_POLITE_RE = re.compile(r"^(请问|帮我|请帮我|麻烦|希望|想请教|请) *")

# very loose check for Chinese characters
_CHINESE_CHAR_RE = re.compile(r"[\u4e00-\u9fff]")


def _strip_polite_words(text: str) -> str:
    """Remove common polite phrases at the beginning of the query."""
    return _POLITE_RE.sub("", text).strip()


def sanitize_query(raw_query: str) -> str:
    """Return a clean keyword string or ``"INVALID_QUERY"``.

    Rules
    -----
    1. If the (raw) query contains < 4 Chinese characters, immediately return
       ``"INVALID_QUERY"``.
    2. Remove polite words such as "请问"、"帮我" etc.
    3. After cleaning, if the query no longer contains any Chinese characters
       (i.e. no obvious dish name / ingredient), return ``"INVALID_QUERY"``.
    4. Otherwise return the trimmed, cleaned query string.
    """
    if len(_CHINESE_CHAR_RE.findall(raw_query)) < 4:
        return "INVALID_QUERY"

    cleaned = _strip_polite_words(raw_query)

    # Must still contain at least one Chinese character that could be a dish or ingredient
    if not _CHINESE_CHAR_RE.search(cleaned):
        return "INVALID_QUERY"

    return cleaned