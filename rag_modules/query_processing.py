"""
查询处理模块 - Query Processing Layer
负责查询扩展、查询改写等预处理操作
"""

import logging
from typing import List, Optional
from dataclasses import dataclass

from langchain_core.language_models import BaseLLM

logger = logging.getLogger(__name__)


@dataclass
class QueryProcessingConfig:
    """查询处理配置"""
    enable_expansion: bool = False
    expansion_type: str = "multi_query"  # "multi_query" or "hyde"
    num_expanded_queries: int = 3


class QueryExpander:
    """查询扩展器 - 支持 Multi-Query 和 HyDE"""
    
    def __init__(self, llm: BaseLLM, config: Optional[QueryProcessingConfig] = None):
        """
        初始化查询扩展器
        
        Args:
            llm: LangChain LLM 实例
            config: 查询处理配置
        """
        self.llm = llm
        self.config = config or QueryProcessingConfig()
    
    def expand(self, query: str) -> List[str]:
        """
        扩展查询（根据配置选择扩展方式）
        
        Args:
            query: 原始查询
            
        Returns:
            扩展后的查询列表
        """
        if not self.config.enable_expansion:
            return [query]
        
        if self.config.expansion_type == "hyde":
            return self.hyde_expand(query)
        else:
            return self.multi_query_expand(query)
    
    def multi_query_expand(self, query: str, num_queries: Optional[int] = None) -> List[str]:
        """
        Multi-Query 扩展: 生成多个语义相似的查询变体
        
        Args:
            query: 原始查询
            num_queries: 生成的查询数量
            
        Returns:
            扩展后的查询列表（包含原始查询）
        """
        num_queries = num_queries or self.config.num_expanded_queries
        
        prompt = f"""你是一个查询扩展助手。请为以下查询生成 {num_queries} 个语义相似但表述不同的变体查询。
每个查询单独一行，不要编号。

原始查询: {query}

变体查询:"""
        
        try:
            response = self.llm.invoke(prompt)
            expanded = response.content if hasattr(response, 'content') else str(response)
            queries = [q.strip() for q in expanded.strip().split('\n') if q.strip()]
            queries = [query] + queries[:num_queries]
            logger.info(f"Multi-Query 扩展: 1 -> {len(queries)} 个查询")
            return queries
        except Exception as e:
            logger.warning(f"Multi-Query 扩展失败: {e}, 使用原始查询")
            return [query]
    
    def hyde_expand(self, query: str) -> List[str]:
        """
        HyDE (Hypothetical Document Embeddings): 生成假设性文档用于检索
        
        Args:
            query: 原始查询
            
        Returns:
            [原始查询, 假设性文档]
        """
        prompt = f"""请根据以下问题，写一段可能包含答案的文档内容。
不需要真正回答问题，只需要生成一段看起来像是包含答案的文档片段。

问题: {query}

文档内容:"""
        
        try:
            response = self.llm.invoke(prompt)
            hyde_doc = response.content if hasattr(response, 'content') else str(response)
            logger.info(f"HyDE 扩展完成: 生成 {len(hyde_doc)} 字符的假设文档")
            return [query, hyde_doc.strip()]
        except Exception as e:
            logger.warning(f"HyDE 扩展失败: {e}, 使用原始查询")
            return [query]


class QueryProcessor:
    """
    查询处理器 - 统一的查询预处理入口
    
    可扩展支持: 查询改写、拼写纠错、意图识别等
    """
    
    def __init__(self, llm: Optional[BaseLLM] = None, config: Optional[QueryProcessingConfig] = None):
        """
        初始化查询处理器
        
        Args:
            llm: LangChain LLM 实例（用于需要 LLM 的处理步骤）
            config: 查询处理配置
        """
        self.llm = llm
        self.config = config or QueryProcessingConfig()
        self._expander: Optional[QueryExpander] = None
    
    @property
    def expander(self) -> Optional[QueryExpander]:
        """延迟加载查询扩展器"""
        if self._expander is None and self.llm is not None:
            self._expander = QueryExpander(self.llm, self.config)
        return self._expander
    
    def process(self, query: str) -> List[str]:
        """
        处理查询
        
        Args:
            query: 原始查询
            
        Returns:
            处理后的查询列表
        """
        queries = [query]
        
        # 查询扩展
        if self.config.enable_expansion and self.expander:
            queries = self.expander.expand(query)
        
        return queries
