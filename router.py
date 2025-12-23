"""Intent Router
使用 LLM Zero-shot 判断用户查询属于 FACTUAL_RETRIEVAL / COMPLEX_TASK / GENERATION。
返回字符串 "FACTUAL_RETRIEVAL"、"COMPLEX_TASK" 或 "GENERATION"。
"""
from __future__ import annotations

import logging
import os

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_openai import ChatOpenAI

logger = logging.getLogger(__name__)


# 为避免循环依赖，这里单独实现一个简易的 LLM getter

def _get_llm(temperature: float = 0.0):
    """Return an OpenAI-compatible Chat model instance.

    DeepSeek API key should be provided via the ``DEEPSEEK_API_KEY`` environment
    variable; otherwise a ``ValueError`` is raised so that callers are aware of
    the mis-configuration early.
    """
    api_key = os.getenv("DEEPSEEK_API_KEY")
    if not api_key:
        raise ValueError("请设置 DEEPSEEK_API_KEY 环境变量")

    return ChatOpenAI(
        model="deepseek-chat",
        temperature=temperature,
        openai_api_key=api_key,
        openai_api_base="https://api.deepseek.com",
    )


# ==== Prompt templates ======================================================

SYSTEM_PROMPT = (
    "# 角色: QueryRouter，只做意图分类。\n"
    "# 决策标准\n"
    "1. 问题涉及具体事实检索（“是什么/用什么食材/做法/起源/热量…”） → FACTUAL_RETRIEVAL\n"
    "2. 问题需要多步骤规划、比较、推荐组合或安排顺序 → COMPLEX_TASK\n"
    "3. 其余偏常识/创意回答 → GENERATION\n"
    "# 只返回纯文本：FACTUAL_RETRIEVAL | COMPLEX_TASK | GENERATION，不得包含其他字符。"
)

PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", SYSTEM_PROMPT),
            ("human", "用户问题: {query}"),
        ]
    )


# ==== Public API ============================================================

def route_intent(query: str) -> str:
    """Use LLM zero-shot reasoning to route *query* to an intent string.

    Possible return values: ``FACTUAL_RETRIEVAL``, ``COMPLEX_TASK`` and
    ``GENERATION``. In case of any error or un-parsable model output the
    function defaults to ``GENERATION`` to keep the UX intact instead of
    crashing.
    """

    chain = PROMPT | _get_llm() | StrOutputParser()

    try:
        raw: str = chain.invoke({"query": query}).strip()
        logger.debug("Router raw output: %s", raw)
        raw_upper = raw.upper()

        if raw_upper in {"FACTUAL_RETRIEVAL", "COMPLEX_TASK", "GENERATION"}:
            return raw_upper

        # 模型可能输出多余的文本，尝试在其中提取关键词
        if "FACTUAL_RETRIEVAL" in raw_upper:
            return "FACTUAL_RETRIEVAL"
        if "COMPLEX_TASK" in raw_upper:
            return "COMPLEX_TASK"
        if "GENERATION" in raw_upper:
            return "GENERATION"
    except Exception as exc:  # pylint: disable=broad-except
        logger.warning("Router 解析失败，默认 GENERATION: %s", exc)

    # 默认兜底
    return "GENERATION"
