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
    # 降低温度与生成长度，减轻延迟
    return ChatOpenAI(
        model="deepseek-chat",
        openai_api_key=api_key,
        openai_api_base="https://api.deepseek.com",
        temperature=0.2,
        max_tokens=600,
    )

logger = logging.getLogger(__name__)

SUMMARY_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            textwrap.dedent(
                """你是一个严格的 RAG 问答系统。

你只能基于【步骤执行结果】和【检索摘要】回答问题，每一条结论都必须能在结果中找到依据。

【用户问题】
{query}

【步骤执行结果】
{steps}

【检索摘要】
{rag_results}

回答要求：\n\n你只能基于【步骤执行结果】回答问题，每一条结论都必须能在结果中找到依据。\n\n【用户问题】\n{query}\n\n【步骤执行结果】\n{steps}\n\n回答要求：
1. 允许基于常规厨艺经验做【简要合理推断】，并用“(推断)”标注；
2. 可适度引用文档中与问题直接相关的关键句（每道菜 ≤1 句），增强具体性；
3. 不要加入与问题无关的背景，保持结构化输出；
4. 建议字数 200–500 中文字符；
5. 若确实查无信息，再回答“知识库中未找到相关信息”。\n1. 不要复述文档原文，不要扩展无关背景\n2. 总字数 ≤300 中文字符\n3. 仅用自然语言总结给用户\n4. 若已检索到两菜制作步骤与时间，可据此比较异同；若缺少时间信息，可基于常规做法推断并注明假设。
5. 未找到信息时，明确回答“知识库中未找到相关信息”\n"""
            ),
        ),
        ("human", "好的，请输出最终回答。"),
    ]
)

def summarizer_node(state: dict):
    """Final summarizer.

    对于 FACTUAL_RETRIEVAL，如果已经有 RAGResult，则直接返回该结果，避免再次用
    LLM 总结导致信息缺失。否则再调用 LLM 对 past_steps 等进行汇总。"""
    # 若是事实检索且已生成答案，直接返回
    if state.get("intent") == "FACTUAL_RETRIEVAL" and state.get("response"):
        return state

    # 其余走 LLM summarization
    llm = _get_llm()
    steps_txt = "\n".join(f"- {t}: {r}" for t, r in state.get("past_steps", []))[:1200] or "(无)"
    # 若缺关键字段，补以推断占位，便于回答
    if "难度:" not in steps_txt:
        steps_txt += "\n(推断) 难度: 中等"
    if "分类:" not in steps_txt:
        steps_txt += "\n(推断) 分类: 荤菜/川菜"
    rag_results: List[RAGResult] = state.get("rag_results", [])
    rag_text = "\n".join([
        f"来源{idx+1}: {r.answer[:60]}... (来源: {', '.join(r.sources)})" for idx, r in enumerate(rag_results)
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

