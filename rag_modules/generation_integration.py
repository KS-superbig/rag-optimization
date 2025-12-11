"""
生成集成模块 - 增强版
支持: 结构化 Prompt、内联引用、多轮对话、幻觉控制
"""

import os
import logging
from typing import List, Optional, Dict, Any, Generator, Union

from langchain_core.prompts import ChatPromptTemplate, PromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langchain_core.documents import Document
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

logger = logging.getLogger(__name__)


# ============================================================
# 结构化 Prompt 模板
# ============================================================

SYSTEM_PROMPT_BASE = """# Role
你是一位专业的烹饪助手，专门帮助用户解答食谱和烹饪相关问题。

# Constraints (必须严格遵守)
1. **严格基于上下文**: 你的回答必须完全基于提供的食谱信息，不得编造任何不在上下文中的内容。
2. **内联引用**: 当提及具体的食材、步骤或技巧时，必须标注来源，格式为 [来源: 菜品名称]。
3. **诚实承认不足**: 如果上下文中没有相关信息，必须明确说明"我找不到相关的食谱信息"，不要猜测或编造。
4. **区分多个来源**: 如果上下文包含多个食谱，需要清晰区分各个来源的信息。

# Style
- 语言亲切自然，像一位有经验的朋友在分享烹饪心得
- 回答结构清晰，重点突出
- 适当使用 emoji 增加可读性"""

BASIC_ANSWER_TEMPLATE = """# Context (食谱信息)
{context}

# Task
请根据上述食谱信息回答用户的问题。记住：
- 必须使用内联引用标注信息来源
- 如果上下文为空或不相关，回复"我找不到相关的食谱信息，请尝试换个问法或询问其他菜品。"

# User Question
{question}

# Answer (请使用内联引用)"""

STEP_BY_STEP_TEMPLATE = """# Context (食谱信息)
{context}

# Task
请根据上述食谱信息，为用户提供详细的分步骤烹饪指导。

## 输出格式要求
请按以下结构组织回答（可根据实际内容灵活调整）：

### 🥘 菜品介绍
[简要介绍菜品特点，标注来源]

### 🛒 所需食材
[列出食材和用量，每项标注来源，格式: - 食材名 用量 [来源: 菜品名]]

### 👨‍🍳 制作步骤
[详细步骤，每步标注来源]

### 💡 制作技巧（可选）
[仅在原文有实用技巧时包含，标注来源]

## 重要提醒
- 每个信息点都必须使用 [来源: 菜品名称] 格式标注
- 如果上下文为空，回复"我找不到相关的食谱信息"
- 不要编造上下文中没有的内容

# User Question
{question}

# Answer"""

NO_CONTEXT_RESPONSE = "我找不到相关的食谱信息，请尝试换个问法或询问其他菜品。"


class GenerationIntegrationModule:
    """生成集成模块 - 负责LLM集成和回答生成"""
    
    def __init__(
        self, 
        model_name: str = "deepseek-chat", 
        temperature: float = 0.1, 
        max_tokens: int = 2048
    ):
        """
        初始化生成集成模块
            
        Args:
            model_name: 模型名称
            temperature: 生成温度
            max_tokens: 最大token数
        """
        self.model_name = model_name
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.llm = None
        self.setup_llm()
    
    def setup_llm(self):
        """初始化大语言模型"""
        logger.info(f"正在初始化LLM: {self.model_name}")

        api_key = os.getenv("DEEPSEEK_API_KEY")
        if not api_key:
            raise ValueError("请设置 DEEPSEEK_API_KEY 环境变量")

        self.llm = ChatOpenAI(
            model=self.model_name,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            openai_api_key=api_key,
            openai_api_base="https://api.deepseek.com"
        )
        
        logger.info("LLM初始化完成")

    def generate_basic_answer(
        self, 
        query: str, 
        context_docs: List[Document],
        chat_history: Optional[List[Dict[str, str]]] = None
    ) -> str:
        """
        生成基础回答（支持多轮对话）

        Args:
            query: 用户查询
            context_docs: 上下文文档列表
            chat_history: 聊天历史 [{"role": "user/assistant", "content": "..."}]

        Returns:
            生成的回答
        """
        context = self._build_context(context_docs)
        
        # 检查上下文是否为空
        if not context_docs or context == NO_CONTEXT_RESPONSE:
            return NO_CONTEXT_RESPONSE

        # 构建消息列表
        messages = self._build_messages(
            system_prompt=SYSTEM_PROMPT_BASE,
            user_template=BASIC_ANSWER_TEMPLATE,
            query=query,
            context=context,
            chat_history=chat_history
        )

        response = self.llm.invoke(messages)
        return response.content

    def generate_step_by_step_answer(
        self, 
        query: str, 
        context_docs: List[Document],
        chat_history: Optional[List[Dict[str, str]]] = None
    ) -> str:
        """
        生成分步骤回答（支持多轮对话）

        Args:
            query: 用户查询
            context_docs: 上下文文档列表
            chat_history: 聊天历史

        Returns:
            分步骤的详细回答
        """
        context = self._build_context(context_docs)
        
        if not context_docs or context == NO_CONTEXT_RESPONSE:
            return NO_CONTEXT_RESPONSE

        messages = self._build_messages(
            system_prompt=SYSTEM_PROMPT_BASE,
            user_template=STEP_BY_STEP_TEMPLATE,
            query=query,
            context=context,
            chat_history=chat_history
        )

        response = self.llm.invoke(messages)
        return response.content

    def generate_basic_answer_stream(
        self, 
        query: str, 
        context_docs: List[Document],
        chat_history: Optional[List[Dict[str, str]]] = None
    ) -> Generator[str, None, None]:
        """
        生成基础回答 - 流式输出

        Args:
            query: 用户查询
            context_docs: 上下文文档列表
            chat_history: 聊天历史

        Yields:
            生成的回答片段
        """
        context = self._build_context(context_docs)
        
        if not context_docs or context == NO_CONTEXT_RESPONSE:
            yield NO_CONTEXT_RESPONSE
            return

        messages = self._build_messages(
            system_prompt=SYSTEM_PROMPT_BASE,
            user_template=BASIC_ANSWER_TEMPLATE,
            query=query,
            context=context,
            chat_history=chat_history
        )

        for chunk in self.llm.stream(messages):
            if chunk.content:
                yield chunk.content

    def generate_step_by_step_answer_stream(
        self, 
        query: str, 
        context_docs: List[Document],
        chat_history: Optional[List[Dict[str, str]]] = None
    ) -> Generator[str, None, None]:
        """
        生成详细步骤回答 - 流式输出

        Args:
            query: 用户查询
            context_docs: 上下文文档列表
            chat_history: 聊天历史

        Yields:
            详细步骤回答片段
        """
        context = self._build_context(context_docs)
        
        if not context_docs or context == NO_CONTEXT_RESPONSE:
            yield NO_CONTEXT_RESPONSE
            return

        messages = self._build_messages(
            system_prompt=SYSTEM_PROMPT_BASE,
            user_template=STEP_BY_STEP_TEMPLATE,
            query=query,
            context=context,
            chat_history=chat_history
        )

        for chunk in self.llm.stream(messages):
            if chunk.content:
                yield chunk.content

    def _build_messages(
        self,
        system_prompt: str,
        user_template: str,
        query: str,
        context: str,
        chat_history: Optional[List[Dict[str, str]]] = None
    ) -> List[Union[SystemMessage, HumanMessage, AIMessage]]:
        """
        构建消息列表（支持聊天历史）
        
        Args:
            system_prompt: 系统提示词
            user_template: 用户消息模板
            query: 当前查询
            context: 上下文
            chat_history: 聊天历史
            
        Returns:
            消息列表
        """
        messages = [SystemMessage(content=system_prompt)]
        
        # 添加聊天历史
        if chat_history:
            for msg in chat_history:
                role = msg.get("role", "user")
                content = msg.get("content", "")
                if role == "user":
                    messages.append(HumanMessage(content=content))
                elif role == "assistant":
                    messages.append(AIMessage(content=content))
        
        # 添加当前查询
        user_content = user_template.format(context=context, question=query)
        messages.append(HumanMessage(content=user_content))
        
        return messages

    def _build_context(self, docs: List[Document], max_length: int = 3000) -> str:
        """
        构建上下文字符串（增强版，便于 LLM 引用）
        
        Args:
            docs: 文档列表
            max_length: 最大长度
            
        Returns:
            格式化的上下文字符串
        """
        if not docs:
            return NO_CONTEXT_RESPONSE
        
        context_parts = []
        current_length = 0
        
        for i, doc in enumerate(docs, 1):
            # 提取元数据
            dish_name = doc.metadata.get('dish_name', f'食谱{i}')
            category = doc.metadata.get('category', '未分类')
            difficulty = doc.metadata.get('difficulty', '未知')
            
            # 构建结构化的文档块（便于 LLM 识别和引用）
            doc_text = f"""
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
📖 来源: {dish_name}
📂 分类: {category} | 难度: {difficulty}
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
{doc.page_content}
"""
            
            # 检查长度限制
            if current_length + len(doc_text) > max_length:
                if not context_parts:
                    # 至少保留一个文档（截断）
                    context_parts.append(doc_text[:max_length])
                break
            
            context_parts.append(doc_text)
            current_length += len(doc_text)
        
        return "\n".join(context_parts)

    def query_rewrite(self, query: str) -> str:
        """
        智能查询重写 - 让大模型判断是否需要重写查询

        Args:
            query: 原始查询

        Returns:
            重写后的查询或原查询
        """
        prompt = PromptTemplate(
            template="""
你是一个智能查询分析助手。请分析用户的查询，判断是否需要重写以提高食谱搜索效果。

原始查询: {query}

分析规则：
1. **具体明确的查询**（直接返回原查询）：
   - 包含具体菜品名称：如"宫保鸡丁怎么做"、"红烧肉的制作方法"
   - 明确的制作询问：如"蛋炒饭需要什么食材"、"糖醋排骨的步骤"

2. **模糊不清的查询**（需要重写）：
   - 过于宽泛：如"做菜"、"有什么好吃的"
   - 缺乏具体信息：如"川菜"、"素菜"

重写原则：保持原意，增加相关烹饪术语，保持简洁。

请只输出最终查询（不需要解释）:""",
            input_variables=["query"]
        )

        chain = prompt | self.llm | StrOutputParser()
        response = chain.invoke({"query": query}).strip()

        if response != query:
            logger.info(f"查询已重写: '{query}' → '{response}'")
        else:
            logger.info(f"查询无需重写: '{query}'")

        return response

    def query_router(self, query: str) -> str:
        """
        查询路由 - 根据查询类型选择不同的处理方式

        Args:
            query: 用户查询

        Returns:
            路由类型 ('list', 'detail', 'general')
        """
        prompt = ChatPromptTemplate.from_template("""
根据用户的问题，将其分类为以下三种类型之一：

1. 'list' - 用户想要获取菜品列表或推荐
2. 'detail' - 用户想要具体的制作方法或详细信息
3. 'general' - 其他一般性问题

请只返回分类结果：list、detail 或 general

用户问题: {query}

分类结果:""")

        chain = prompt | self.llm | StrOutputParser()
        result = chain.invoke({"query": query}).strip().lower()

        return result if result in ['list', 'detail', 'general'] else 'general'

    def generate_list_answer(
        self, 
        query: str, 
        context_docs: List[Document],
        chat_history: Optional[List[Dict[str, str]]] = None
    ) -> str:
        """
        生成列表式回答 - 适用于推荐类查询

        Args:
            query: 用户查询
            context_docs: 上下文文档列表
            chat_history: 聊天历史

        Returns:
            列表式回答
        """
        if not context_docs:
            return NO_CONTEXT_RESPONSE

        # 提取菜品名称（去重）
        dish_names = []
        for doc in context_docs:
            dish_name = doc.metadata.get('dish_name', '未知菜品')
            if dish_name not in dish_names:
                dish_names.append(dish_name)

        # 构建简洁的列表回答
        if len(dish_names) == 1:
            return f"为您推荐：{dish_names[0]}"
        elif len(dish_names) <= 3:
            items = "\n".join([f"{i+1}. {name}" for i, name in enumerate(dish_names)])
            return f"为您推荐以下菜品：\n{items}"
        else:
            items = "\n".join([f"{i+1}. {name}" for i, name in enumerate(dish_names[:3])])
            return f"为您推荐以下菜品：\n{items}\n\n还有其他 {len(dish_names)-3} 道菜品可供选择。"

    def generate_with_verification(
        self, 
        query: str, 
        context_docs: List[Document],
        chat_history: Optional[List[Dict[str, str]]] = None
    ) -> Dict[str, Any]:
        """
        带验证的生成（返回结构化结果）
        
        Args:
            query: 用户查询
            context_docs: 上下文文档列表
            chat_history: 聊天历史
            
        Returns:
            包含回答和元信息的字典
        """
        answer = self.generate_basic_answer(query, context_docs, chat_history)
        
        # 提取引用的来源
        sources = []
        for doc in context_docs:
            dish_name = doc.metadata.get('dish_name', '未知')
            if dish_name not in sources:
                sources.append(dish_name)
        
        return {
            "answer": answer,
            "sources": sources,
            "num_context_docs": len(context_docs),
            "has_context": len(context_docs) > 0 and answer != NO_CONTEXT_RESPONSE
        }
