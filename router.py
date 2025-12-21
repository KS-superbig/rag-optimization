"""Intent Router
使用 LLM Zero-shot 判断用户查询属于 FACTUAL_RETRIEVAL 还是 GENERATION。
返回字符串 "FACTUAL_RETRIEVAL" 或 "GENERATION"。
"""
from __future__ import annotations

import logging
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_openai import ChatOpenAI
import os

logger = logging.getLogger(__name__)

# 为避免循环依赖，这里单独实现一个简易的 LLM getter

def _get_llm(temperature: float = 0.0):
    api_key = os.getenv("DEEPSEEK_API_KEY")
    if not api_key:
        raise ValueError("请设置 DEEPSEEK_API_KEY 环境变量")
    return ChatOpenAI(
        model="deepseek-chat",
        temperature=temperature,
        openai_api_key=api_key,
        openai_api_base="https://api.deepseek.com",
    )


def route_intent(query: str) -> str:
    """LLM Zero-shot 路由。"""

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                """# 角色你是 QueryRouter，仅决定 “是否需要外部检索”。\n# 决策标准\n1. 若问题中出现 “是什么 / 需要什么食材 / 步骤 / 做法 / 历史 / 起源 / 热量” 等客观信息，返回 \"FACTUAL_RETRIEVAL\"。\n2. 若问题是 “推荐 / 帮我想 / 有没有创意 / 怎样搭配” 且可直接常识生成，返回 \"GENERATION\"。\n3. 其余全部返回 \"GENERATION\"（宁可错过，不要误检）。\n# 输出只返回纯文本 \"FACTUAL_RETRIEVAL\" 或 \"GENERATION\"，不得附带其他字符。""",
            ),
            ("human", "用户问题: {query}"),
        ]
    )
    chain = prompt | _get_llm() | StrOutputParser()

    try:
        raw = chain.invoke({"query": query}).strip().upper()
        logger.debug("Router raw output: %s", raw)
        if raw in ("FACTUAL_RETRIEVAL", "GENERATION"):
            intent = raw
        else:
            # 容错：若模型输出多余文本，尝试提取关键词
            if "FACTUAL_RETRIEVAL" in raw:
                intent = "FACTUAL_RETRIEVAL"
            elif "GENERATION" in raw:
                intent = "GENERATION"
            else:
                intent = "GENERATION"
    except Exception as e:
        logger.warning("Router 解析失败，默认 GENERATION: %s", e)
        intent = "GENERATION"
    return intent

