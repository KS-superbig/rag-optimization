"""Final summarizer node for LangGraph."""
from __future__ import annotations
import logging, textwrap
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_openai import ChatOpenAI
from typing import List
import os
from dataclasses import dataclass

@dataclass
class RAGResult:
    answer: str
    sources: list[str]

def _get_llm():
    api_key = os.getenv("DEEPSEEK_API_KEY")
    from langchain_openai import ChatOpenAI
    return ChatOpenAI(model="deepseek-chat", openai_api_key=api_key, openai_api_base="https://api.deepseek.com", temperature=0.7)

logger = logging.getLogger(__name__)

SUMMARY_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            textwrap.dedent(
                """你是一个中文美食问答与推荐助手。\n\n【用户问题】\n{query}\n\n【系统已完成的内部步骤】\n{steps}\n\n【检索到的资料（如果有）】\n{rag_results}\n\n现在请你生成【最终回答】，要求：\n1. 直接回答用户问题，不要提及“步骤、Planner、Agent、工具”\n2. 内容要具体、详细、对普通用户有帮助\n3. 如果是“想吃什么 / 推荐类”问题：\n   - 明确给出 3~5 个具体菜品\n   - 每个菜品用 1~2 句话说明口味和特色\n4. 如果检索资料为空，可以基于常识合理生成\n5. 语言自然，不要像技术文档\n\n开始生成最终回答："""
            ),
        ),
        ("human", "好的，请输出最终回答。"),
    ]
)

def summarizer_node(state: dict):
    llm = _get_llm()
    steps_txt = "\n".join(f"- {t}: {r[:60]}" for t, r in state.get("past_steps", [])) or "(无)"
    rag_results: List[RAGResult] = state.get("rag_results", [])
    rag_text = "\n".join([
        f"来源{idx+1}: {r.answer[:80]}... (来源: {', '.join(r.sources)})" for idx, r in enumerate(rag_results)
    ]) or "(无)"

    prompt = SUMMARY_PROMPT | llm | StrOutputParser()
    final_answer = prompt.invoke(
        {
            "query": state.get("input", ""),
            "steps": steps_txt,
            "rag_results": rag_text,
        }
    )
    return {**state, "response": final_answer}

