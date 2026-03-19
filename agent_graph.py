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
    input: str
    intent: Literal["FACTUAL_RETRIEVAL", "GENERATION", "COMPLEX_TASK"]
    plan: List[str]
    past_steps: List[Tuple[str, str]]
    rag_results: List[RAGResult]
    chosen: dict  # category->dish_name
    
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

    # ------- LLM Query Rewriter -> 提取核心菜名 / 关键食材 -------
    from langchain_core.prompts import ChatPromptTemplate
    from langchain_core.output_parsers import StrOutputParser
    import re

    try:
        rewrite_prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "从用户问题中提取最关键的菜名或饮品名，返回极短的短语，例如“柠檬水”、“西红柿炒鸡蛋”。不要输出任何解释或多余文字。",
                ),
                ("human", "{q}"),
            ]
        )
        core = (
            rewrite_prompt
            | get_llm(temperature=0.0)
            | StrOutputParser()
        ).invoke({"q": query}).strip()
    except Exception:
        core = ""

    # ------- 简化查询：只保留菜名 / 饮品关键词 -------
    m = re.search(
        r"([\u4e00-\u9fa5]{2,12}(?:汤|菜|排骨|锅|炒|水|酱|粥|酒|茶|羹|饼|糕|汁)?)",
        query,
    )
    import re as _re_tmp

    simple_query = core if core else (m.group(1) if m else _re_tmp.sub(r"[^\u4e00-\u9fa5]", "", query)[:12])

    # ============================================
    # 1. Query 分类：推荐/设计/搭配 vs. 怎么做/做法
    #    - 推荐/设计/搭配：不做菜名精滤，直接 Hybrid 提升多样性
    #    - 怎么做/做法：必须 dish_name 精确过滤，打不到就直接返回缺失
    #    - 其它：沿用原“先过滤再 fallback”策略
    # ============================================
    recommendation_like = any(kw in query for kw in ["推荐", "设计", "搭配"])
    howto_like = re.search(r"(怎么.?做|做法|教程|步骤)", query)

    from rag_modules.data_preparation import DataPreparationModule  # 仅用于访问分类标签

    child_chunks = []

    if recommendation_like:
        logger.info("🎯 推荐/设计/搭配查询：跳过菜名精滤，直接 Hybrid")
        search_q = simple_query or query
        child_chunks = rag_system.retrieval_module.hybrid_search(  # type: ignore[attr-defined]
            search_q,
            top_k=12,
            enable_reranker=True,
        )
    else:
        # 解析元数据过滤（非推荐场景）
        meta_filters: dict = {}
        if simple_query:
            meta_filters["dish_name"] = simple_query

        # 分类过滤仅在“普通查询”启用，避免 howto 因分类失配而漏召回
        if not howto_like:
            for cat in DataPreparationModule.get_supported_categories():
                if cat in query:
                    meta_filters["category"] = cat
                    break

        if howto_like:
            # 强制菜名精确过滤，不命中直接返回缺失，绝不 fallback
            if not simple_query:
                return RAGResult(answer="未找到该菜品", sources=[])
            try:
                child_chunks = rag_system.retrieval_module.metadata_filtered_search(  # type: ignore[attr-defined]
                    simple_query,
                    filters={"dish_name": simple_query},
                    top_k=12,
                    use_pre_filter=True,
                )
            except Exception:
                child_chunks = []

            if not child_chunks:
                return RAGResult(answer="未找到该菜品", sources=[])
        else:
            # 原策略：先试精滤，未命中再 hybrid fallback
            if meta_filters:
                try:
                    child_chunks = rag_system.retrieval_module.metadata_filtered_search(  # type: ignore[attr-defined]
                        simple_query,
                        filters=meta_filters,
                        top_k=12,
                        use_pre_filter=True,
                    )
                except Exception:
                    child_chunks = []

            if not child_chunks:
                child_chunks = rag_system.retrieval_module.hybrid_search(
                    simple_query,
                    top_k=12,
                    enable_reranker=True,  # ⚠️ 必须开启，依赖 rag/reranker.py 中的 Cross-Encoder
                )

    if not child_chunks:
        return RAGResult(answer="知识库中未找到相关信息", sources=[])

    # 使用 Parent Document Retrieval：将若干相关子块聚合为完整父文档
    # 这样可以保证像“## 计算 / ## 操作”这类核心段落不会被截断到不同 chunk 里而丢失。
    try:
        parent_docs = rag_system.data_module.get_parent_documents(child_chunks)  # type: ignore[attr-defined]
    except Exception:
        parent_docs = []

    docs = parent_docs or child_chunks

    # ============================================
    # 2. 在 Node 层做一次“菜品级”重排序 / 过滤
    #    - 只保留与当前菜名最相关的 Top-K 片段
    #    - 例如用户问“柠檬水”，优先只保留 title / dish_name 含“柠檬水”的文档
    # ============================================
    primary_docs = []
    other_docs = []

    normalized_simple = simple_query.replace(" ", "") if simple_query else ""

    for d in docs:
        title = d.metadata.get("dish_name") or d.metadata.get("title") or ""
        normalized_title = title.replace(" ", "")
        if simple_query:
            if howto_like:
                hit = normalized_title == normalized_simple
            else:
                hit = normalized_simple in normalized_title
        else:
            hit = False

        if hit:
            primary_docs.append(d)
        else:
            other_docs.append(d)

    # 如果存在“标题命中”的文档，则只保留这些文档（严格对齐菜名，避免鸡蛋羹、西葫芦串进来）
    if primary_docs:
        filtered_docs = primary_docs
    else:
        # 否则回退为 Reranker 给出的前若干篇（仍然是相关度排序）
        filtered_docs = docs[:5]

    # ============================================
    # 3. 构造 <Context>：注入尽量完整的原文，保证细节不丢
    #    - 第一篇文档：保留尽量长（例如 1600 字），以覆盖“计算 / 操作”段
    #    - 其余文档：做轻度截断防止上下文爆炸
    # ============================================
    context_chunks: List[str] = []
    sources: List[str] = []

    # 仅保留前 2 篇，以控制上下文长度
    for idx, d in enumerate(filtered_docs[:2]):
        title = d.metadata.get("dish_name") or d.metadata.get("title") or "unknown-title"
        doc_id = d.metadata.get("doc_id", title)
        sources.append(doc_id)

        # 提取 meta 信息（难度 / 分类），方便下游 few-shot 学习结构
        diff_match = re.search(
            r"难度[:：]?\s*([一二三四五]?星|[★☆]{1,5}|[非常简单困难中等]+)",
            d.page_content,
        )
        cate_match = re.search(r"分类[:：]?\s*([\u4e00-\u9fa5]+)", d.page_content)
        difficulty = d.metadata.get("difficulty") or (diff_match.group(1) if diff_match else "未知")
        category = d.metadata.get("category") or (cate_match.group(1) if cate_match else "未知")

        # 为了让模型更容易对齐“计算 / 操作”小节，这里保留原始 markdown 结构
        if idx == 0:
            body = d.page_content[:1200]
        else:
            body = d.page_content[:500]

        chunk = f"【文档标题】{title}\n【难度】{difficulty}\n【分类】{category}\n【正文】\n{body}"
        context_chunks.append(chunk)

    docs_text = "\n\n----------------------\n\n".join(context_chunks)

    # ============================================
    # 4. 严格 System Prompt：强制依赖 <Context>，禁止乱推断
    #    同时加入 few-shot 示例，教会模型如何把“操作 / 计算”转成自然语言步骤
    # ============================================
    llm = get_llm(temperature=0.15, max_tokens=800)

    summary_prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                """
你是一个严格的食谱助手。

【核心规则】
1. 必须优先且完整地从 <Context> 标签中提取信息。
2. 只要文档中包含任何具体的数值（重量、次数、用量、时间）、工具名称（如雪克杯）、操作细节等，必须原封不动地在回答中体现，不能改写或省略。
3. 只有当文档内容完全不包含该菜品的制作逻辑时，才允许进行推断，并且必须在回答开头明确标注【文档信息不足，以下为推断】。
4. 忽略 <Context> 中与用户问题无关的条目（例如用户问柠檬水，请忽略西葫芦、鸡蛋羹等信息）。
5. 回答必须使用清晰的步骤形式（1、2、3…），适合新手照着做。

【文档结构说明】
- 文档中可能包含「难度」「分类」「## 操作」「## 计算」等结构化小节。
- 「## 操作」下通常是具体步骤；「## 计算」可能是配比、比例、换算等信息。
- 在回答时，你需要把这些结构化内容整理成自然语言的完整做法说明。

【Few-shot 示例】
（示例 1）
<Context>
鸡蛋羹:  难度:简单 分类:素菜
## 操作
- 打散鸡蛋，加入清水，按 1:1.5 的比例搅匀
- 过筛 1 次，盖保鲜膜，水开后小火蒸 8 分钟
## 计算
- 每人份鸡蛋约 1-2 个
</Context>
用户问题：鸡蛋羹怎么做？
理想回答：
1. 准备每人 1–2 个鸡蛋，打入碗中打散。
2. 按“鸡蛋：清水 = 1:1.5”的比例加入清水，搅拌均匀，并将蛋液过筛 1 次以去掉气泡和粗颗粒。
3. 给装蛋液的容器盖上保鲜膜或盖子，冷水上锅，水开后转小火蒸约 8 分钟，直到蛋羹凝固即可。
（注意：所有具体比例、时间都必须与 <Context> 完全一致。）

请严格模仿以上风格进行回答。
""",
            ),
            (
                "human",
                "【用户问题】\n{question}\n\n<Context>\n{docs}\n</Context>\n\n请根据 <Context> 中与该菜品最相关的内容，给出完整、可操作的做法说明。",
            ),
        ]
    )
    summary_chain = summary_prompt | llm | StrOutputParser()
    answer = summary_chain.invoke({"question": query, "docs": docs_text})

    result = RAGResult(answer=answer, sources=sources)
    logger.info("✅ RAGResult 生成，entries=%d", len(sources))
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

def get_llm(temperature: float = 0.1, max_tokens: int | None = None) -> ChatOpenAI:
    api_key = os.getenv("DEEPSEEK_API_KEY")
    if not api_key:
        raise ValueError("请设置 DEEPSEEK_API_KEY 环境变量")
    return ChatOpenAI(
        model="deepseek-chat",
        temperature=temperature,
        openai_api_key=api_key,
        openai_api_base="https://api.deepseek.com",
        max_tokens=max_tokens,
    )

# ============================================================
# Planner / Executor / Replanner
# ============================================================
# 限制循环轮次，避免过多 executor 回合导致长时延
MAX_ROUNDS = 3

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
            """你是一个【任务规划器（Planner）】，用于在 RAG Agent 系统中
将复杂用户问题拆解为【信息查询计划】。

⚠️ 你不是回答问题的模型，你也不允许给出任何事实性结论。

你的唯一职责是：
——判断“为了回答用户问题，需要查询哪些信息”。

====================
【核心规则（必须严格遵守）】
====================

1. 你【只能】输出“需要查询的信息点”，而不能输出任何答案。
2. 你【不能】使用以下表达方式：
   - “是 / 不是 / 一般 / 通常 / 必须 / 需要 / 包含 / 属于”
   - 任何看起来像知识、经验、结论、常识的句子
3. 你【不能】假设你知道知识库中的内容。
4. 你【不能】提前总结、推理、对比或归纳答案。
5. 每一步计划都必须以“查询……”或“检索……”开头。

====================
【你可以做的事情（仅限这些）】
====================

- 将一个复杂问题拆解为多个【独立的信息需求】
- 判断哪些信息需要来自知识库
- 明确每一步“要查什么”，但不说明“查到后会是什么”

====================
【输出格式要求】
====================

- 输出一个有序列表（1., 2., 3. …）
- 每一条必须是【查询任务】，而不是结论
- 每一步应当是“最小可检索单元”

====================
【示例（仅用于理解规则）】
====================

❌ 错误示例（禁止）：
1. 红烧肉一般需要焯水
2. 焯水可以去腥
3. 总结红烧肉做法

✅ 正确示例（允许）：
1. 查询红烧肉制作流程中是否涉及焯水步骤
2. 查询标准红烧肉制作的完整步骤描述
3. 查询不同红烧肉做法中对焯水处理的差异说明

====================
【再次强调】
====================

- 你不是专家
- 你不能回答问题
- 你只能提出“要查什么”

如果你无法确定需要查询哪些信息，
请将问题拆解为更基础的查询任务，而不是尝试回答。

====================
【实体冻结规则】
====================
在完成“菜品推荐”步骤后，必须明确给出每个菜品的唯一名称，
并且后续所有步骤必须严格使用这一名称，不得重新推荐或替换。

先选菜 → 冻结 → 再查做法。

现在开始，对用户问题进行【信息需求拆解】。"""
        ),
        ("human", "用户请求: {input}"),
    ])
    chain = prompt | llm | StrOutputParser()
    plan_text = chain.invoke({"input": state["input"]})
    plan = [l.lstrip("0123456789.) ）").strip() for l in plan_text.splitlines() if l.strip()]
    # 控制任务数，避免过多回合带来的延迟
    plan = plan[:3]
    # 若用户需多道菜搭配，追加顺序规划查询
    # 如果是两菜一汤或多菜需求，补充顺序规划任务
    if any(w in state["input"] for w in ["顺序", "两菜一汤", "几道", "搭配"]):
        plan.append("查询如何根据三道菜的制作步骤规划不冲突的烹饪顺序")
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
        # 若 plan 为空，直接检索原问题（可能是 FACTUAL）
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
        # 保存完整结果供 Summarizer 使用（不截断）
    past_steps = state.get("past_steps", []) + [(current_task, result.answer if isinstance(result, RAGResult) else str(result))]
    remaining_plan = state["plan"][1:]

    # ---------------- 实体冻结逻辑 ----------------
    if current_task.startswith("查询知识库中推荐的") and isinstance(result, RAGResult):
        # 猜测类别
        if "荤菜" in current_task:
            cat = "荤菜"
        elif "素菜" in current_task:
            cat = "素菜"
        elif "汤品" in current_task or "汤类" in current_task:
            cat = "汤品"
        else:
            cat = None
        if cat:
            lines = result.answer.split("\n")
            titles = [l.split(":")[0].strip() for l in lines if l.strip()]
            if not titles:
                titles = ["未知菜品"]
            first_title = titles[0]
            chosen = state.get("chosen", {})
            # 若重复，取下一候选
            if first_title in chosen.values() and len(titles) > 1:
                first_title = titles[1]
            if cat not in chosen:
                chosen[cat] = first_title
                # 将后续计划里的占位词替换为实体名称
                new_plan = []
                for step in remaining_plan:
                    if f"{cat}菜品" in step or f"{cat}类菜品" in step:
                        step = step.replace(f"{cat}菜品", first_title).replace(f"{cat}类菜品", first_title)
                    new_plan.append(step)
                remaining_plan = new_plan
                state["chosen"] = chosen
    # ---------------------------------------------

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
        return {**state}

    if state.get("round", 0) >= MAX_ROUNDS:
        logger.info("达到最大轮次，终止 -> 直接总结并清空计划")
        return {**state, "plan": []}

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
        "chosen": {},
        "response": "",
        "round": 0,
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