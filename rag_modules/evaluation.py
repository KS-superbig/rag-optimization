"""
RAGAS 评估模块
用于评估 RAG 系统的性能指标
"""

import os
import json
import logging
from datetime import datetime
from typing import List, Dict, Any, Optional

from datasets import Dataset
from ragas import evaluate
from ragas.metrics import (
    faithfulness,
    answer_relevancy,
    context_precision,
    context_recall
)
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from langchain_openai import ChatOpenAI
from langchain_huggingface import HuggingFaceEmbeddings

logger = logging.getLogger(__name__)


class RAGEvaluationModule:
    """RAG 评估模块 - 使用 RAGAS 框架评估系统性能"""

    # 预定义的合成评估数据集（基于食谱领域）
    SYNTHETIC_EVAL_DATA = [
        {
            "question": "宫保鸡丁需要哪些食材？",
            "ground_truth": "宫保鸡丁需要鸡胸肉、花生米、干辣椒、花椒、葱姜蒜等食材"
        },
        {
            "question": "红烧肉怎么做才好吃？",
            "ground_truth": "红烧肉需要五花肉切块，先焯水去腥，然后炒糖色，加入调料慢炖至软烂入味"
        },
        {
            "question": "有什么简单的素菜推荐？",
            "ground_truth": "简单的素菜包括清炒时蔬、蒜蓉西兰花、醋溜白菜等"
        },
        {
            "question": "鸡蛋羹怎么蒸才嫩滑？",
            "ground_truth": "鸡蛋羹要嫩滑需要蛋液和温水1:1.5比例，过滤气泡，盖保鲜膜，中小火蒸10-15分钟"
        },
        {
            "question": "麻辣香锅的制作步骤是什么？",
            "ground_truth": "麻辣香锅需要先将食材分别处理，然后炒制香料底料，最后将所有食材一起翻炒入味"
        },
        {
            "question": "做汤需要注意什么？",
            "ground_truth": "做汤需要注意火候控制，一般先大火烧开再转小火慢炖，调味要适量"
        },
        {
            "question": "早餐有什么快手菜推荐？",
            "ground_truth": "快手早餐包括煎蛋、三明治、粥类、豆浆油条等简单易做的食物"
        },
        {
            "question": "如何做一道荤菜？",
            "ground_truth": "荤菜制作一般需要肉类食材，经过腌制、烹饪等步骤，注意火候和调味"
        }
    ]

    def __init__(self, rag_system):
        """
        初始化评估模块

        Args:
            rag_system: RAG 系统实例
        """
        self.rag_system = rag_system
        self.llm = None
        self.embeddings = None
        self.eval_results = None
        self._setup_eval_models()

    def _setup_eval_models(self):
        """设置评估用的 LLM 和 Embeddings"""
        logger.info("正在初始化评估模型...")

        api_key = os.getenv("DEEPSEEK_API_KEY")
        if not api_key:
            raise ValueError("请设置 DEEPSEEK_API_KEY 环境变量")

        # 使用 DeepSeek 作为评估 LLM
        base_llm = ChatOpenAI(
            model="deepseek-chat",
            temperature=0,
            openai_api_key=api_key,
            openai_api_base="https://api.deepseek.com"
        )
        self.llm = LangchainLLMWrapper(base_llm)

        # 使用 HuggingFace Embeddings
        base_embeddings = HuggingFaceEmbeddings(
            model_name="BAAI/bge-small-zh-v1.5",
            model_kwargs={'device': 'cpu'},
            encode_kwargs={'normalize_embeddings': True}
        )
        self.embeddings = LangchainEmbeddingsWrapper(base_embeddings)

        logger.info("评估模型初始化完成")

    def generate_eval_dataset(self, custom_questions: Optional[List[Dict]] = None) -> Dataset:
        """
        生成评估数据集

        Args:
            custom_questions: 自定义问题列表，格式为 [{"question": "...", "ground_truth": "..."}]

        Returns:
            Hugging Face Dataset 对象
        """
        logger.info("正在生成评估数据集...")

        # 使用自定义问题或预定义问题
        eval_data = custom_questions if custom_questions else self.SYNTHETIC_EVAL_DATA

        # 准备数据集字段
        questions = []
        answers = []
        contexts = []
        ground_truths = []

        for item in eval_data:
            question = item["question"]
            ground_truth = item["ground_truth"]

            try:
                # 使用 RAG 系统获取答案和上下文
                logger.info(f"处理问题: {question}")

                # 获取检索结果
                if hasattr(self.rag_system, 'retrieval_module') and self.rag_system.retrieval_module:
                    # 检索相关文档
                    retrieved_chunks = self.rag_system.retrieval_module.hybrid_search(
                        question, 
                        top_k=self.rag_system.config.top_k
                    )
                    # 提取上下文文本
                    context_texts = [chunk.page_content for chunk in retrieved_chunks]

                    # 获取父文档用于生成答案
                    parent_docs = self.rag_system.data_module.get_parent_documents(retrieved_chunks)

                    # 生成答案
                    if parent_docs:
                        answer = self.rag_system.generation_module.generate_basic_answer(question, parent_docs)
                    else:
                        answer = "未找到相关信息"
                else:
                    context_texts = []
                    answer = "RAG 系统未初始化"

                questions.append(question)
                answers.append(answer)
                contexts.append(context_texts)
                ground_truths.append(ground_truth)

            except Exception as e:
                logger.warning(f"处理问题 '{question}' 时出错: {e}")
                questions.append(question)
                answers.append(f"处理出错: {str(e)}")
                contexts.append([])
                ground_truths.append(ground_truth)

        # 创建 Dataset
        dataset = Dataset.from_dict({
            "question": questions,
            "answer": answers,
            "contexts": contexts,
            "ground_truth": ground_truths
        })

        logger.info(f"评估数据集生成完成，共 {len(dataset)} 条数据")
        return dataset


    def run_evaluation(self, dataset: Optional[Dataset] = None) -> Dict[str, Any]:
        """
        执行 RAGAS 评估

        Args:
            dataset: 评估数据集，如果为 None 则自动生成

        Returns:
            评估结果字典
        """
        logger.info("开始执行 RAGAS 评估...")

        # 如果没有提供数据集，则生成
        if dataset is None:
            dataset = self.generate_eval_dataset()

        # 定义评估指标
        metrics = [
            faithfulness,        # 忠实度：答案是否基于上下文
            answer_relevancy,    # 答案相关性：答案是否回答了问题
            context_precision,   # 上下文精确度：检索的上下文是否相关
            context_recall       # 上下文召回率：是否检索到所有相关信息
        ]

        try:
            # 执行评估
            results = evaluate(
                dataset=dataset,
                metrics=metrics,
                llm=self.llm,
                embeddings=self.embeddings
            )

            self.eval_results = results
            logger.info("RAGAS 评估完成")

            return results

        except Exception as e:
            logger.error(f"评估执行失败: {e}")
            raise

    def print_results(self, results = None):
        """
        打印评估结果

        Args:
            results: 评估结果，如果为 None 则使用最近一次的结果
        """
        results = results or self.eval_results
        if results is None:
            print("❌ 没有可用的评估结果")
            return

        print("\n" + "=" * 60)
        print("📊 RAGAS 评估结果")
        print("=" * 60)

        # 打印总体指标
        print("\n📈 总体指标:")
        print("-" * 40)

        metric_names = {
            'faithfulness': '忠实度 (Faithfulness)',
            'answer_relevancy': '答案相关性 (Answer Relevancy)',
            'context_precision': '上下文精确度 (Context Precision)',
            'context_recall': '上下文召回率 (Context Recall)'
        }

        # 获取分数 - 兼容 RAGAS 0.4.0 的新 API
        scores_dict = {}
        try:
            # 尝试新版 API
            if hasattr(results, '_scores_dict'):
                scores_dict = results._scores_dict
            elif hasattr(results, 'scores'):
                scores_dict = results.scores
            elif hasattr(results, 'to_pandas'):
                # 从 DataFrame 获取平均分
                df = results.to_pandas()
                for key in metric_names.keys():
                    if key in df.columns:
                        scores_dict[key] = df[key].mean()
            elif isinstance(results, dict):
                scores_dict = results
        except Exception as e:
            logger.warning(f"解析结果时出错: {e}")
            # 尝试直接转换为 pandas
            try:
                df = results.to_pandas()
                for key in metric_names.keys():
                    if key in df.columns:
                        scores_dict[key] = df[key].mean()
            except:
                pass

        for key, name in metric_names.items():
            if key in scores_dict:
                score = scores_dict[key]
                # 如果是列表，取平均值
                if isinstance(score, list):
                    score = sum(score) / len(score) if score else None
                if score is not None and isinstance(score, (int, float)) and not (score != score):  # 检查 NaN
                    # 根据分数显示不同的评级
                    if score >= 0.8:
                        rating = "🟢 优秀"
                    elif score >= 0.6:
                        rating = "🟡 良好"
                    elif score >= 0.4:
                        rating = "🟠 一般"
                    else:
                        rating = "🔴 需改进"
                    print(f"  {name}: {score:.4f} {rating}")
                else:
                    print(f"  {name}: N/A (评估失败)")
            else:
                print(f"  {name}: N/A")

        # 计算平均分
        valid_scores = []
        for k, v in scores_dict.items():
            if k in metric_names and v is not None:
                if isinstance(v, list):
                    v = sum(v) / len(v) if v else None
                if v is not None and isinstance(v, (int, float)) and not (v != v):
                    valid_scores.append(v)
        if valid_scores:
            avg_score = sum(valid_scores) / len(valid_scores)
            print("-" * 40)
            print(f"  📊 综合评分: {avg_score:.4f}")

        print("=" * 60)

    def save_results(self, results = None, output_dir: str = "./eval_results"):
        """
        保存评估结果到文件

        Args:
            results: 评估结果
            output_dir: 输出目录
        """
        import os
        from pathlib import Path

        results = results or self.eval_results
        if results is None:
            logger.warning("没有可保存的评估结果")
            return

        # 创建输出目录
        Path(output_dir).mkdir(parents=True, exist_ok=True)

        # 生成时间戳
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        # 保存详细的 DataFrame
        try:
            if hasattr(results, 'to_pandas'):
                csv_path = os.path.join(output_dir, f"eval_details_{timestamp}.csv")
                df = results.to_pandas()
                df.to_csv(csv_path, index=False, encoding='utf-8-sig')
                logger.info(f"详细结果已保存到: {csv_path}")
                print(f"\n💾 详细结果已保存到: {csv_path}")

                # 同时保存汇总 JSON
                json_path = os.path.join(output_dir, f"eval_summary_{timestamp}.json")
                summary = {}
                metric_cols = ['faithfulness', 'answer_relevancy', 'context_precision', 'context_recall']
                for col in metric_cols:
                    if col in df.columns:
                        values = df[col].dropna()
                        if len(values) > 0:
                            summary[col] = float(values.mean())
                
                with open(json_path, 'w', encoding='utf-8') as f:
                    json.dump(summary, f, ensure_ascii=False, indent=2)
                print(f"💾 汇总结果已保存到: {json_path}")
                return json_path
        except Exception as e:
            logger.warning(f"保存结果失败: {e}")

        return None

    def get_improvement_suggestions(self, results = None) -> List[str]:
        """
        根据评估结果生成改进建议

        Args:
            results: 评估结果

        Returns:
            改进建议列表
        """
        results = results or self.eval_results
        if results is None:
            return ["请先运行评估"]

        # 获取分数
        scores_dict = {}
        try:
            if hasattr(results, 'to_pandas'):
                df = results.to_pandas()
                for key in ['faithfulness', 'answer_relevancy', 'context_precision', 'context_recall']:
                    if key in df.columns:
                        values = df[key].dropna()
                        if len(values) > 0:
                            scores_dict[key] = float(values.mean())
        except:
            pass

        suggestions = []

        # 忠实度建议
        if scores_dict.get('faithfulness', 1) < 0.7:
            suggestions.append(
                "🔧 忠实度较低：建议优化 Prompt，强调只使用检索到的信息回答，"
                "避免模型编造内容"
            )

        # 答案相关性建议
        if scores_dict.get('answer_relevancy', 1) < 0.7:
            suggestions.append(
                "🔧 答案相关性较低：建议改进查询理解和 Prompt 设计，"
                "确保答案直接回应用户问题"
            )

        # 上下文精确度建议
        if scores_dict.get('context_precision', 1) < 0.7:
            suggestions.append(
                "🔧 上下文精确度较低：建议优化检索策略，"
                "考虑添加 Reranker 或调整 top_k 参数"
            )

        # 上下文召回率建议
        if scores_dict.get('context_recall', 1) < 0.7:
            suggestions.append(
                "🔧 上下文召回率较低：建议扩大检索范围，"
                "优化文档分块策略或使用查询扩展技术"
            )

        if not suggestions:
            suggestions.append("✅ 各项指标表现良好，继续保持！")

        return suggestions


def run_quick_evaluation(rag_system, num_questions: int = 5) -> Dict[str, Any]:
    """
    快速评估函数 - 便捷入口

    Args:
        rag_system: RAG 系统实例
        num_questions: 评估问题数量

    Returns:
        评估结果
    """
    print("\n🚀 开始快速评估...")

    # 创建评估模块
    eval_module = RAGEvaluationModule(rag_system)

    # 使用部分问题进行快速评估
    quick_data = RAGEvaluationModule.SYNTHETIC_EVAL_DATA[:num_questions]

    # 生成数据集
    dataset = eval_module.generate_eval_dataset(quick_data)

    # 运行评估
    results = eval_module.run_evaluation(dataset)

    # 打印结果
    eval_module.print_results(results)

    # 打印改进建议
    print("\n💡 改进建议:")
    for suggestion in eval_module.get_improvement_suggestions(results):
        print(f"  {suggestion}")

    # 保存结果
    eval_module.save_results(results)

    return results
