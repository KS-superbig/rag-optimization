"""
基于 LangGraph 的 Plan-and-Execute Agent 架构
将现有的 RAG 系统封装为工具，实现复杂任务规划与执行

⚠️ 2025-12 重大更新
1. RAG 输出改为结构化 ``RAGResult``
2. 引入 Intent Router（FACTUAL_RETRIEVAL / GENERATION）
3. 全局单例：Embedder / VectorStore / Cross-Encoder（详见 rag/startup.py、rag/reranker.py）
4. Planner / Replanner 新增 ``round``、``steps`` 与终止逻辑
本文件仅实现与 RAGResult、Router 及简化终止逻辑直接相关的修改，其余性能优化在对应模块中。
"""

from __future__ import annotations

import os
import sys
import logging
from pathlib import Path
from typing import TypedDict, List, Tuple, Literal, Annotated
from dataclasses import dataclass

# 添加模块路径
sys.path.append(str(Path(__file__).parent))

from dotenv import load_dotenv
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages

# 导入现有系统
from main import RecipeRAGSystem
from config import DEFAULT_CONFIG

# Intent router
from router import route_intent
from step_router import classify_step

# 加载环境变量
load_dotenv()

# ============================================================
# Data classes & State definitions
# ============================================================

@dataclass
class RAGResult:
    """结构化 RAG 输出"""
    answer: str
    sources: List[str]

@dataclass
class Step:
    name: str
    critical: bool = True
    fallback: str | None = None  # "llm_generate" | "skip"
    status: Literal["pending", "completed", "failed"] = "pending"

class AgentState(TypedDict):
    """Agent 状态定义"""
    input: str  # 用户原始输入
    intent: Literal["FACTUAL_RETRIEVAL", "GENERATION"]
    plan: List[str]
    past_steps: List[Tuple[str, str]]
    rag_results: List[RAGResult]
    retrieved_docs: List  # List[Document]
    
    response: str
    round: int
    messages: Annotated[List, add_messages]

# ============================================================
# Logger
# ============================================================
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

# ============================================================
# LangSmith handler kwargs
# ============================================================
if os.getenv("LANGCHAIN_TRACING_V2", "false").lower() == "true":
    os.environ["LANGCHAIN_HANDLER_KWARGS"] = "{\"strip_large_inputs\": true}"
    logger.info("✅ LangSmith strip_large_inputs 已启用")

# ============================================================
# Global singleton RAG system (embedder / vectorstore 内部单例)
# ============================================================
_rag_system: RecipeRAGSystem | None = None

def get_rag_system() -> RecipeRAGSystem:
    global _rag_system
    if _rag_system is None:
        logger.info("🔧 正在初始化 RecipeRAGSystem (单例)...")
        _rag_system = RecipeRAGSystem(config=DEFAULT_CONFIG)
        _rag_system.initialize_system()
        _rag_system.build_knowledge_base()
        logger.info("✅ RecipeRAGSystem 初始化完成")
    return _rag_system

# ============================================================
# Tools
# ============================================================

@tool
def recipe_retriever_tool(query: str) -> RAGResult:  # type: ignore[valid-type]
    """搜索具体食谱做法、食材、步骤等信息，返回 RAGResult"""
    rag_system = get_rag_system()
    logger.info("🔍 recipe_retriever_tool 调用: %s", query)
    answer = rag_system.ask_question(query, stream=False)

    # Collect top document ids from retrieval module (如果模块暴露此接口)
    try:
        top_docs = rag_system.retrieval_module.last_retrieved_docs  # type: ignore[attr-defined]
        sources = [d.metadata.get("doc_id", d.metadata.get("dish_name", "unknown")) for d in top_docs][:3]
    except Exception:
        sources = []
    result = RAGResult(answer=str(answer), sources=sources)
    logger.info("✅ RAGResult 生成，字符数=%d, sources=%s", len(result.answer), result.sources)
    return result

@tool
def calculator_tool(expression: str) -> str:
    """简单数学计算工具"""
    allowed = set("0123456789+-*/.() ")
    if not all(c in allowed for c in expression):
        return "错误: 表达式包含不允许的字符"
    try:
        return str(eval(expression))
    except Exception as e:
        return f"计算错误: {e}"

TOOLS = [recipe_retriever_tool, calculator_tool]
TOOL_MAP = {t.name: t for t in TOOLS}

# ============================================================
# LLM getter
# ============================================================

def get_llm(temperature: float = 0.1) -> ChatOpenAI:
    api_key = os.getenv("DEEPSEEK_API_KEY")
    if not api_key:
        raise ValueError("请设置 DEEPSEEK_API_KEY 环境变量")
    return ChatOpenAI(
        model="deepseek-chat",
        temperature=temperature,
        openai_api_key=api_key,
        openai_api_base="https://api.deepseek.com",
    )

# ============================================================
# Planner / Executor / Replanner
# ============================================================
MAX_ROUNDS = 5

def router_node(state: AgentState) -> AgentState:
    logger.info("🚦 Router 节点...")
    intent = route_intent(state["input"])
    logger.info("Intent 判定结果: %s", intent)
    return {**state, "intent": intent}


def planner_node(state: AgentState) -> AgentState:
    # FACTUAL_RETRIEVAL 直接跳过 Planner
    if state["intent"] == "FACTUAL_RETRIEVAL":
        logger.info("📋 Router 判定为 FACTUAL_RETRIEVAL，跳过 Planner")
        return state
    logger.info("📋 进入规划节点 (GENERATION)...")
    llm = get_llm(temperature=0.3)
    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            """你是一个规划专家。将用户的复杂烹饪请求拆解为简单、可执行的步骤列表。(数字编号)""",
        ),
        ("human", "用户请求: {input}"),
    ])
    chain = prompt | llm | StrOutputParser()
    plan_text = chain.invoke({"input": state["input"]})
    plan = [l.lstrip("0123456789.) ）").strip() for l in plan_text.splitlines() if l.strip()]
    logger.info("生成 %d 步骤", len(plan))
    return {**state, "plan": plan, "round": 0}


def executor_node(state: AgentState) -> AgentState:
    # GENERATION intent 无检索，直接 LLM 生成
    if state["intent"] == "GENERATION":
        logger.info("⚙️ GENERATION intent，直接用 LLM 生成答案")
        llm = get_llm()
        final = llm.invoke(state["input"]).content  # type: ignore[attr-defined]
        return {**state, "response": final}

    # FACTUAL_RETRIEVAL：若无计划则直接调用 RAG
    if not state.get("plan"):
        query = state["input"]
        result = recipe_retriever_tool.invoke(query)  # type: ignore[arg-type]
        return {**state, "rag_results": [result], "response": result.answer}

    current_task = state["plan"][0]
    logger.info("⚙️ 执行任务: %s", current_task)

    # Step-level intent
    step_type = classify_step(current_task)
    if step_type == "ACTION":
        logger.info("🔨 ACTION 步骤，无需调用 RAG, 直接完成")
        past_steps = state.get("past_steps", []) + [(current_task, "ACTION_COMPLETED")]
        remaining_plan = state["plan"][1:]
        return {**state, "past_steps": past_steps, "plan": remaining_plan}

    # INFO 步骤继续调用工具
    tool_name = "recipe_retriever_tool"
    if any(op in current_task for op in "*/+-"):
        tool_name = "calculator_tool"
    tool = TOOL_MAP[tool_name]
    result = tool.invoke(current_task)  # type: ignore[arg-type]

    # 更新状态
    past_steps = state.get("past_steps", []) + [(current_task, str(result))]
    remaining_plan = state["plan"][1:]

    rag_results = state.get("rag_results", [])
    if isinstance(result, RAGResult):
        rag_results.append(result)

    return {
        **state,
        "past_steps": past_steps,
        "plan": remaining_plan,
        "rag_results": rag_results,
    }


def replanner_node(state: AgentState) -> AgentState:
    logger.info("🔄 Replanner 节点 round=%d", state.get("round", 0))
    # FACTUAL_RETRIEVAL 直接生成答案
    if state["intent"] == "FACTUAL_RETRIEVAL":
        logger.info("FACTUAL_RETRIEVAL 模式禁用 Replanner，直接生成答案")
        return {**state, "response": _summarise(state)}

    if state.get("round", 0) >= MAX_ROUNDS:
        logger.info("达到最大轮次，终止")
        return state

    if not state.get("plan"):
        logger.info("计划已完成，生成答案")
        return {**state, "response": _summarise(state)}

    # 否则增加轮次并继续
    return {**state, "round": state.get("round", 0) + 1}


def _summarise(state: AgentState) -> str:
    """根据 rag_result 或 past_steps 生成最终答案"""
    if state.get("intent") == "GENERATION":
        return state.get("response", "")
    rags = state.get("rag_results", [])
    if rags:
        lines = []
        for idx, r in enumerate(rags, 1):
            srcs = ", ".join(r.sources) if r.sources else "unknown-source"
            lines.append(f"[{idx}] 来源({srcs}): {r.answer}")
        return "\n".join(lines)
    # fallback 直接拼接执行结果
    return "\n".join(f"{t}: {r}" for t, r in state.get("past_steps", []))

# ============================================================
# Graph 构建
# ============================================================

def create_agent_app() -> "StateGraph":
    workflow = StateGraph(AgentState)
    workflow.add_node("router", router_node)
    workflow.add_node("planner", planner_node)
    workflow.add_node("executor", executor_node)
    workflow.add_node("replanner", replanner_node)

    workflow.set_entry_point("router")
    workflow.add_edge("router", "planner")
    workflow.add_edge("planner", "executor")
    workflow.add_edge("executor", "replanner")

    def _continue(state: AgentState):
        if state.get("plan"):
            return "executor"
        return "summarizer"

    from final_summarizer import summarizer_node
    workflow.add_node("summarizer", summarizer_node)

    workflow.add_conditional_edges(
        "replanner",
        _continue,
        {"executor": "executor", "summarizer": "summarizer"},
    )

    workflow.add_edge("summarizer", END)
    return workflow.compile()

# ============================================================
# CLI demo
# ============================================================

def run_agent(query: str):
    app = create_agent_app()
    init_state: AgentState = {
        "input": query,
        "intent": "FACTUAL_RETRIEVAL",
        "plan": [],
        "past_steps": [],
        "rag_results": [],
        "retrieved_docs": [],
        "response": "",        "round": 0,
        "messages": [],
    }
    for step in app.stream(init_state):
        pass
    final_state = list(step.values())[-1]
    return final_state.get("response", "无结果")

if __name__ == "__main__":
    import sys, textwrap
    if len(sys.argv) > 1:
        query = " ".join(sys.argv[1:]).strip()
        print(run_agent(query))
    else:
        banner = textwrap.dedent(
            """
        ==============================================
        🍽️  Recipe RAG Agent (交互模式)
        输入空行或 Ctrl+C 退出。
        ==============================================
        """
        )
        print(banner)
        try:
            while True:
                user_q = input("👤 问题> ").strip()
                if not user_q:
                    break
                answer = run_agent(user_q)
                print(f"🤖 回答> {answer}\n")
        except KeyboardInterrupt:
            print("\n👋 退出交互模式")