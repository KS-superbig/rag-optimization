"""
检索优化模块 - Retrieval Layer
负责: Hybrid Search, RRF Fusion, Cross-Encoder Reranking
"""

import logging
from typing import List, Dict, Any, Optional
from dataclasses import dataclass

from langchain_community.vectorstores import FAISS
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document

logger = logging.getLogger(__name__)


@dataclass
class RetrievalConfig:
    """检索配置类"""
    # 基础检索参数
    vector_top_k: int = 25
    bm25_top_k: int = 25
    final_top_k: int = 5
    
    # RRF参数
    rrf_k: int = 60
    
    # Cross-Encoder配置
    enable_reranker: bool = True
    reranker_model: str = "BAAI/bge-reranker-v2-m3"
    reranker_top_k: int = 5
    
    # 分数阈值
    score_threshold: Optional[float] = None


from rag_modules.startup import load_cross_encoder

class CrossEncoderReranker:
    """Cross-Encoder 重排器"""
    
    def __init__(self, model_name: str = "BAAI/bge-reranker-v2-m3"):
        self.model_name = model_name
        # 单例加载
        self._model, self._device = load_cross_encoder(model_name)  # type: ignore
        if self._model is None:
            logger.warning("Cross-Encoder 未启用（使用 MMR/embedding score 作为后备）")
        
    @property
    def model(self):
        """延迟加载模型"""
        if self._model is None:
            try:
                from sentence_transformers import CrossEncoder
                logger.info(f"正在加载 Cross-Encoder 模型: {self.model_name}")
                self._model = CrossEncoder(self.model_name)
                logger.info("Cross-Encoder 模型加载完成")
            except ImportError:
                raise ImportError(
                    "请安装 sentence-transformers: pip install sentence-transformers"
                )
            except Exception as e:
                logger.error(f"加载 Cross-Encoder 模型失败: {e}")
                raise
        return self._model
    
    def rerank(
        self,
        query: str,
        documents: List[Document],
        top_k: int = 5,
    ) -> List[Document]:
        """
        使用 Cross-Encoder 对文档进行重排
        
        Args:
            query: 查询文本
            documents: 待重排的文档列表
            top_k: 返回的文档数量
            
        Returns:
            重排后的文档列表
        """
        if not documents:
            return []
        # 限制 rerank 文档数，避免性能问题
        documents = documents[: min(len(documents), 10)]  # top_k<=10 for rerank

        # 如果模型不可用直接返回截断列表
        if self._model is None:
            return documents[:top_k]
        
        try:
            # 构建 query-document 对
            pairs = [[query, doc.page_content] for doc in documents]
            
            # 计算相关性分数
            scores = self.model.predict(pairs)
            
            # 将分数与文档配对并排序
            doc_score_pairs = list(zip(documents, scores))
            doc_score_pairs.sort(key=lambda x: x[1], reverse=True)
            
            # 添加分数到元数据并返回 top_k
            reranked_docs = []
            for doc, score in doc_score_pairs[:top_k]:
                doc.metadata['reranker_score'] = float(score)
                reranked_docs.append(doc)
                logger.debug(f"Reranker - 文档: {doc.page_content[:50]}... 分数: {score:.4f}")
            
            logger.info(f"Cross-Encoder 重排完成: {len(documents)} -> {len(reranked_docs)} 文档")
            return reranked_docs
            
        except Exception as e:
            logger.error(f"Cross-Encoder 重排失败: {e}")
            return documents[:top_k]


class RetrievalOptimizationModule:
    """
    检索优化模块
    
    Pipeline: Hybrid Search (Vector + BM25) -> RRF Fusion -> Cross-Encoder Reranking
    """
    
    def __init__(
        self, 
        vectorstore: FAISS, 
        chunks: List[Document],
        config: Optional[RetrievalConfig] = None
    ):
        """
        初始化检索优化模块
        
        Args:
            vectorstore: FAISS向量存储
            chunks: 文档块列表
            config: 检索配置
        """
        self.vectorstore = vectorstore
        self.chunks = chunks
        self.config = config or RetrievalConfig()
        self._reranker: Optional[CrossEncoderReranker] = None
        
        self.setup_retrievers()

    @property
    def reranker(self) -> CrossEncoderReranker:
        """延迟加载 Cross-Encoder Reranker"""
        if self._reranker is None:
            self._reranker = CrossEncoderReranker(self.config.reranker_model)
        return self._reranker

    def setup_retrievers(self):
        """设置向量检索器和BM25检索器"""
        logger.info("正在设置检索器...")

        self.vector_retriever = self.vectorstore.as_retriever(
            search_type="similarity",
            search_kwargs={"k": self.config.vector_top_k}
        )

        self.bm25_retriever = BM25Retriever.from_documents(
            self.chunks,
            k=self.config.bm25_top_k
        )

        logger.info(
            f"检索器设置完成 (Vector Top-K: {self.config.vector_top_k}, "
            f"BM25 Top-K: {self.config.bm25_top_k})"
        )

    def hybrid_search(
        self, 
        query: str, 
        top_k: Optional[int] = None,
        enable_reranker: Optional[bool] = None
    ) -> List[Document]:
        """
        混合检索（单查询）
        
        Args:
            query: 查询文本
            top_k: 返回结果数量
            enable_reranker: 是否启用 Cross-Encoder 重排
            
        Returns:
            检索到的文档列表
        """
        return self.hybrid_search_multi([query], top_k, enable_reranker)

    def hybrid_search_multi(
        self, 
        queries: List[str], 
        top_k: Optional[int] = None,
        enable_reranker: Optional[bool] = None
    ) -> List[Document]:
        """
        混合检索（支持多查询，用于 Query Expansion 场景）
        
        Pipeline: Hybrid Search -> RRF Fusion -> Cross-Encoder Reranking
        
        Args:
            queries: 查询文本列表（可来自 Query Expansion）
            top_k: 返回结果数量
            enable_reranker: 是否启用 Cross-Encoder 重排
            
        Returns:
            检索到的文档列表
        """
        top_k = top_k or self.config.final_top_k
        use_reranker = enable_reranker if enable_reranker is not None else self.config.enable_reranker
        
        try:
            # Step 1: Hybrid Search for all queries
            all_vector_docs = []
            all_bm25_docs = []
            
            for q in queries:
                vector_docs = self.vector_retriever.invoke(q)
                bm25_docs = self.bm25_retriever.invoke(q)
                all_vector_docs.extend(vector_docs)
                all_bm25_docs.extend(bm25_docs)
            
            # Step 2: RRF Fusion
            rrf_docs = self._rrf_rerank(all_vector_docs, all_bm25_docs, k=self.config.rrf_k)
            
            # Step 3: Cross-Encoder Reranking (可选)
            if use_reranker:
                candidates = rrf_docs[:max(50, top_k * 10)]
                # 使用第一个查询（原始查询）进行重排
                final_docs = self.reranker.rerank(queries[0], candidates, top_k=top_k)
            else:
                final_docs = rrf_docs[:top_k]
            
            # 应用分数阈值过滤
            if self.config.score_threshold is not None:
                final_docs = [
                    doc for doc in final_docs 
                    if doc.metadata.get('reranker_score', 1.0) >= self.config.score_threshold
                ]
            
            # 缓存最后一次检索结果供外部引用
            self.last_retrieved_docs = final_docs  # type: ignore[attr-defined]
            return final_docs
            
        except Exception as e:
            logger.error(f"混合检索失败: {e}")
            return self.vectorstore.similarity_search(queries[0], k=top_k)

    def metadata_filtered_search(
        self, 
        query: str, 
        filters: Dict[str, Any], 
        top_k: int = 5,
        use_pre_filter: bool = True
    ) -> List[Document]:
        """
        带元数据过滤的检索
        
        Args:
            query: 查询文本
            filters: 元数据过滤条件
            top_k: 返回结果数量
            use_pre_filter: 是否使用预过滤
            
        Returns:
            过滤后的文档列表
        """
        try:
            if use_pre_filter:
                # FAISS 通过 filter 参数实现过滤
                filtered_docs = self.vectorstore.similarity_search(
                    query,
                    k=top_k * 3,
                    filter=filters
                )
                
                if self.config.enable_reranker and filtered_docs:
                    filtered_docs = self.reranker.rerank(query, filtered_docs, top_k=top_k)
                else:
                    filtered_docs = filtered_docs[:top_k]
                    
                return filtered_docs
            else:
                return self._post_filter_search(query, filters, top_k)
                
        except Exception as e:
            logger.error(f"元数据过滤检索失败: {e}")
            return self._post_filter_search(query, filters, top_k)

    def _post_filter_search(
        self, 
        query: str, 
        filters: Dict[str, Any], 
        top_k: int
    ) -> List[Document]:
        """后过滤检索"""
        docs = self.hybrid_search(query, top_k=top_k * 3, enable_reranker=False)
        
        filtered_docs = []
        for doc in docs:
            if self._match_filters(doc, filters):
                filtered_docs.append(doc)
                if len(filtered_docs) >= top_k:
                    break
        
        if self.config.enable_reranker and filtered_docs:
            filtered_docs = self.reranker.rerank(query, filtered_docs, top_k=top_k)
        
        return filtered_docs
    
    def _match_filters(self, doc: Document, filters: Dict[str, Any]) -> bool:
        """检查文档是否匹配过滤条件"""
        for key, value in filters.items():
            if key not in doc.metadata:
                return False
            doc_value = doc.metadata[key]
            if isinstance(value, list):
                if doc_value not in value:
                    return False
            elif doc_value != value:
                return False
        return True

    def _rrf_rerank(
        self, 
        vector_docs: List[Document], 
        bm25_docs: List[Document], 
        k: int = 60
    ) -> List[Document]:
        """
        使用RRF (Reciprocal Rank Fusion) 算法重排文档
        """
        doc_scores: Dict[int, float] = {}
        doc_objects: Dict[int, Document] = {}

        for rank, doc in enumerate(vector_docs):
            doc_id = hash(doc.page_content)
            doc_objects[doc_id] = doc
            rrf_score = 1.0 / (k + rank + 1)
            doc_scores[doc_id] = doc_scores.get(doc_id, 0) + rrf_score

        for rank, doc in enumerate(bm25_docs):
            doc_id = hash(doc.page_content)
            doc_objects[doc_id] = doc
            rrf_score = 1.0 / (k + rank + 1)
            doc_scores[doc_id] = doc_scores.get(doc_id, 0) + rrf_score

        sorted_docs = sorted(doc_scores.items(), key=lambda x: x[1], reverse=True)

        reranked_docs = []
        for doc_id, final_score in sorted_docs:
            if doc_id in doc_objects:
                doc = doc_objects[doc_id]
                doc.metadata['rrf_score'] = final_score
                reranked_docs.append(doc)

        logger.info(
            f"RRF重排完成: 向量检索{len(vector_docs)}个, "
            f"BM25检索{len(bm25_docs)}个, 合并后{len(reranked_docs)}个"
        )

        return reranked_docs

    def simple_search(self, query: str, top_k: int = 5) -> List[Document]:
        """简单向量检索（不使用任何优化）"""
        return self.vectorstore.similarity_search(query, k=top_k)
    
    def search_with_scores(self, query: str, top_k: int = 5) -> List[tuple]:
        """带分数的检索"""
        return self.vectorstore.similarity_search_with_score(query, k=top_k)
