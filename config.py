"""
RAG系统配置文件
"""

from dataclasses import dataclass, field
from typing import Dict, Any, Optional

@dataclass
class RAGConfig:
    """RAG系统配置类"""

    # 路径配置
    data_path: str = "./data/C8/cook"  # 数据文件夹路径
    index_save_path: str = "./vector_index"

    # 模型配置
    embedding_model: str = "BAAI/bge-small-zh-v1.5"
    llm_model: str = "deepseek-chat"
    
    # Reranker 配置
    reranker_model: str = "BAAI/bge-reranker-v2-m3"
    enable_reranker: bool = True

    # 检索配置
    top_k: int = 3
    vector_top_k: int = 25  # 向量检索候选数
    bm25_top_k: int = 25    # BM25检索候选数
    rrf_k: int = 60         # RRF平滑参数
    
    # Query Expansion 配置
    enable_query_expansion: bool = False
    query_expansion_type: str = "multi_query"  # "multi_query" or "hyde"
    num_expanded_queries: int = 3
    
    # Contextual Compression 配置
    enable_compression: bool = False
    
    # 分数阈值
    score_threshold: Optional[float] = None

    # 生成配置
    temperature: float = 0.1
    max_tokens: int = 2048

    def __post_init__(self):
        """初始化后的处理"""
        pass
    
    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> 'RAGConfig':
        """从字典创建配置对象"""
        return cls(**config_dict)
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return {
            'data_path': self.data_path,
            'index_save_path': self.index_save_path,
            'embedding_model': self.embedding_model,
            'llm_model': self.llm_model,
            'reranker_model': self.reranker_model,
            'enable_reranker': self.enable_reranker,
            'top_k': self.top_k,
            'vector_top_k': self.vector_top_k,
            'bm25_top_k': self.bm25_top_k,
            'rrf_k': self.rrf_k,
            'enable_query_expansion': self.enable_query_expansion,
            'query_expansion_type': self.query_expansion_type,
            'num_expanded_queries': self.num_expanded_queries,
            'enable_compression': self.enable_compression,
            'score_threshold': self.score_threshold,
            'temperature': self.temperature,
            'max_tokens': self.max_tokens
        }

# 默认配置实例
DEFAULT_CONFIG = RAGConfig()
