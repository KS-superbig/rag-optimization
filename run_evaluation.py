"""
RAG 系统评估脚本
使用 RAGAS 框架评估 RAG 系统性能
"""

import os
import sys
import logging
from pathlib import Path

# 添加模块路径
sys.path.append(str(Path(__file__).parent))

from dotenv import load_dotenv
from config import DEFAULT_CONFIG
from rag_modules import (
    DataPreparationModule,
    IndexConstructionModule,
    RetrievalOptimizationModule,
    GenerationIntegrationModule,
    RAGEvaluationModule,
    run_quick_evaluation
)

# 加载环境变量
load_dotenv()

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class RAGSystemForEval:
    """用于评估的 RAG 系统简化版"""

    def __init__(self):
        self.config = DEFAULT_CONFIG
        self.data_module = None
        self.index_module = None
        self.retrieval_module = None
        self.generation_module = None

    def initialize(self):
        """初始化系统"""
        print("🚀 正在初始化 RAG 系统用于评估...")

        # 检查 API 密钥
        if not os.getenv("DEEPSEEK_API_KEY"):
            raise ValueError("请设置 DEEPSEEK_API_KEY 环境变量")

        # 1. 初始化数据准备模块
        print("📁 初始化数据准备模块...")
        self.data_module = DataPreparationModule(self.config.data_path)

        # 2. 初始化索引构建模块
        print("🔍 初始化索引构建模块...")
        self.index_module = IndexConstructionModule(
            model_name=self.config.embedding_model,
            index_save_path=self.config.index_save_path
        )

        # 3. 初始化生成集成模块
        print("🤖 初始化生成集成模块...")
        self.generation_module = GenerationIntegrationModule(
            model_name=self.config.llm_model,
            temperature=self.config.temperature,
            max_tokens=self.config.max_tokens
        )

        # 4. 构建知识库
        self._build_knowledge_base()

        print("✅ RAG 系统初始化完成！")

    def _build_knowledge_base(self):
        """构建知识库"""
        print("\n📚 正在构建知识库...")

        # 尝试加载已保存的索引
        vectorstore = self.index_module.load_index()

        if vectorstore is not None:
            print("✅ 成功加载已保存的向量索引！")
            self.data_module.load_documents()
            chunks = self.data_module.chunk_documents()
        else:
            print("🔨 构建新索引...")
            self.data_module.load_documents()
            chunks = self.data_module.chunk_documents()
            vectorstore = self.index_module.build_vector_index(chunks)
            self.index_module.save_index()

        # 初始化检索优化模块
        self.retrieval_module = RetrievalOptimizationModule(vectorstore, chunks)

        # 显示统计信息
        stats = self.data_module.get_statistics()
        print(f"\n📊 知识库统计:")
        print(f"   文档总数: {stats['total_documents']}")
        print(f"   文本块数: {stats['total_chunks']}")


def main():
    """主函数"""
    print("=" * 60)
    print("🧪 RAG 系统 RAGAS 评估")
    print("=" * 60)

    try:
        # 初始化 RAG 系统
        rag_system = RAGSystemForEval()
        rag_system.initialize()

        # 运行快速评估（使用 5 个问题）
        print("\n" + "=" * 60)
        print("📊 开始 RAGAS 评估")
        print("=" * 60)

        results = run_quick_evaluation(rag_system, num_questions=5)

        print("\n" + "=" * 60)
        print("✅ 评估完成！")
        print("=" * 60)

    except Exception as e:
        logger.error(f"评估过程出错: {e}")
        print(f"\n❌ 错误: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
