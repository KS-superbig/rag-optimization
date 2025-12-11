"""
后处理模块 - Post-Processing Layer
负责: Contextual Compression, 结果过滤等
"""

import logging
from typing import List, Optional
from dataclasses import dataclass

from langchain_core.documents import Document
from langchain_core.language_models import BaseLLM

logger = logging.getLogger(__name__)


@dataclass
class PostProcessingConfig:
    """后处理配置"""
    enable_compression: bool = False


class ContextualCompressor:
    """上下文压缩器 - 提取文档中与查询相关的部分"""
    
    def __init__(self, llm: BaseLLM):
        """
        初始化上下文压缩器
        
        Args:
            llm: LangChain LLM 实例
        """
        self.llm = llm
    
    def compress(self, query: str, documents: List[Document]) -> List[Document]:
        """
        压缩文档，只保留与查询相关的内容
        
        Args:
            query: 查询文本
            documents: 文档列表
            
        Returns:
            压缩后的文档列表
        """
        compressed_docs = []
        
        for doc in documents:
            try:
                prompt = f"""请从以下文档中提取与问题最相关的内容。只返回相关内容，不要添加解释。
如果文档与问题完全无关，返回"无相关内容"。

问题: {query}

文档内容:
{doc.page_content}

相关内容:"""
                
                response = self.llm.invoke(prompt)
                compressed = response.content if hasattr(response, 'content') else str(response)
                compressed = compressed.strip()
                
                if compressed and compressed != "无相关内容":
                    new_doc = Document(
                        page_content=compressed,
                        metadata={
                            **doc.metadata, 
                            'compressed': True, 
                            'original_length': len(doc.page_content)
                        }
                    )
                    compressed_docs.append(new_doc)
                    
            except Exception as e:
                logger.warning(f"文档压缩失败: {e}, 保留原始文档")
                compressed_docs.append(doc)
        
        logger.info(f"上下文压缩完成: {len(documents)} -> {len(compressed_docs)} 文档")
        return compressed_docs


class PostProcessor:
    """
    后处理器 - 统一的后处理入口
    """
    
    def __init__(
        self, 
        llm: Optional[BaseLLM] = None, 
        config: Optional[PostProcessingConfig] = None
    ):
        """
        初始化后处理器
        
        Args:
            llm: LangChain LLM 实例
            config: 后处理配置
        """
        self.llm = llm
        self.config = config or PostProcessingConfig()
        self._compressor: Optional[ContextualCompressor] = None
    
    @property
    def compressor(self) -> Optional[ContextualCompressor]:
        """延迟加载压缩器"""
        if self._compressor is None and self.llm is not None:
            self._compressor = ContextualCompressor(self.llm)
        return self._compressor
    
    def process(self, query: str, documents: List[Document]) -> List[Document]:
        """
        处理检索结果
        
        Args:
            query: 查询文本
            documents: 文档列表
            
        Returns:
            处理后的文档列表
        """
        result = documents
        
        if self.config.enable_compression and self.compressor:
            result = self.compressor.compress(query, result)
        
        return result
