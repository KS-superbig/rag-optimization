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
    bm25_top_k: int = 15
    enable_bm25: bool = True
    bm25_weight: float = 0.3  # 下调 BM25 对 RRF 的贡献，降低噪声
    final_top_k: int = 5
    
    # RRF参数
    rrf_k: int = 60
    
    # Cross-Encoder配置
    # 默认使用本地已存在的 sentence-transformers 多语言模型，避免额外下载大模型
    enable_reranker: bool = True
    reranker_model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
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
                import os

                local_model_or_path = os.getenv("RERANKER_MODEL_PATH", "").strip() or self.model_name
                logger.info(
                    "正在懒加载 Cross-Encoder 模型: %s (local_files_only=%s)",
                    local_model_or_path,
                    True,
                )
                # 与 startup.load_cross_encoder 保持一致：强制只用本地缓存 / 路径
                self._model = CrossEncoder(
                    local_model_or_path,
                    local_files_only=True,
                )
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

            # 动态阈值：保留接近最高分的文档，避免只剩一个候选
            max_score = doc_score_pairs[0][1] if doc_score_pairs else 0
            reranked_docs = []
            for doc, score in doc_score_pairs:
                doc.metadata['reranker_score'] = float(score)
                if score >= max_score - 0.05:  # 允许分数接近的候选进入
                    reranked_docs.append(doc)
                if len(reranked_docs) >= top_k:
                    break

            logger.info(f"Cross-Encoder 重排完成: {len(documents)} -> {len(reranked_docs)} 文档 (max_score={max_score:.4f})")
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

        if self.config.enable_bm25:
            self.bm25_retriever = BM25Retriever.from_documents(
                self.chunks,
                k=self.config.bm25_top_k
            )
        else:
            self.bm25_retriever = None

        logger.info(
            f"检索器设置完成 (Vector Top-K: {self.config.vector_top_k}, "
            f"BM25 Top-K: {self.config.bm25_top_k if self.config.enable_bm25 else 0})"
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
            
            def _strip_generic(raw_q: str) -> str:
                import re
                generic = ["怎么做", "怎么制作", "制作方法", "做法", "步骤", "教程", "方法", "怎么", "制作"]
                cleaned = raw_q
                for g in generic:
                    cleaned = cleaned.replace(g, "")
                cleaned = re.sub(r"[，。,.!?！？]", " ", cleaned)
                return cleaned.strip() or raw_q

            for q in queries:
                vector_docs = self.vector_retriever.invoke(q)
                bm25_docs = []
                if self.bm25_retriever is not None:
                    bm25_q = _strip_generic(q)
                    bm25_docs = self.bm25_retriever.invoke(bm25_q)
                all_vector_docs.extend(vector_docs)
                all_bm25_docs.extend(bm25_docs)
            
            # Step 2: RRF Fusion
            rrf_docs = self._rrf_rerank(all_vector_docs, all_bm25_docs, k=self.config.rrf_k)
            
            # Step 3: Cross-Encoder Reranking (可选)
            if use_reranker:
                candidates = rrf_docs[:max(80, top_k * 20)]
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

            # ---------------- 菜名优先重排 ----------------
            # 为了解决“检索到的全部是其他菜（如鸡蛋羹），而没把目标菜（如柠檬水）送进 Context”的问题，
            # 这里在最终返回前增加一道极轻量的基于 dish_name/title 的重排：
            # - 若有文档的 dish_name/title 文本中包含原始查询中的核心短语（例如“柠檬水”），则这些文档优先排在最前面。
            # - 仅在存在命中时生效，不改变原本的相对排序。
            if final_docs:
                raw_q = queries[0]
                core = raw_q.strip()
                # 简单抽取 2~8 个连续中文作为核心菜名/饮品名
                import re as _re_core
                m = _re_core.search(r"([\u4e00-\u9fa5]{2,8})", core)
                if m:
                    core_phrase = m.group(1)
                    hit_docs = []
                    other_docs = []
                    for d in final_docs:
                        name = d.metadata.get("dish_name") or d.metadata.get("title") or ""
                        if core_phrase and core_phrase in name:
                            hit_docs.append(d)
                        else:
                            other_docs.append(d)
                    if hit_docs:
                        final_docs = hit_docs + other_docs
                        final_docs = final_docs[:top_k]
            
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

        # 下调 BM25 对融合分数的贡献，减少噪声干扰
        bm25_weight = getattr(self.config, "bm25_weight", 0.3)
        for rank, doc in enumerate(bm25_docs):
            doc_id = hash(doc.page_content)
            doc_objects[doc_id] = doc
            rrf_score = (1.0 / (k + rank + 1)) * bm25_weight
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
