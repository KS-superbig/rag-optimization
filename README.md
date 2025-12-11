# RAG问答系统优化版

一个高性能的检索增强生成（RAG）问答系统，专门针对中文食谱问答场景进行了深度优化。本系统集成了多种先进的检索和生成技术，提供准确、可靠的问答服务。

## ✨ 核心特性

### 🔍 多策略检索优化
- **混合检索（Hybrid Search）**：结合向量检索和BM25关键词检索，兼顾语义理解和精确匹配
- **RRF融合（Reciprocal Rank Fusion）**：智能融合多种检索结果，提升召回率
- **Cross-Encoder重排序**：使用BAAI/bge-reranker-v2-m3模型对检索结果进行精确重排
- **元数据过滤**：支持按分类、难度等元数据进行精确过滤

### 📝 智能查询处理
- **查询路由**：自动识别查询类型（列表查询/详细查询/一般查询）
- **查询重写**：使用LLM智能优化用户查询，提升检索效果
- **查询扩展**：支持Multi-Query和HyDE两种扩展策略（可选）

### 🤖 增强生成能力
- **结构化Prompt**：精心设计的Prompt模板，确保回答质量和格式
- **内联引用**：自动标注信息来源，提高可追溯性
- **多轮对话**：支持上下文记忆的连续对话
- **流式输出**：支持实时流式生成，提升用户体验
- **幻觉控制**：严格基于上下文，避免编造信息

### 📊 系统评估
- **RAGAS评估框架**：集成RAGAS，提供专业的评估指标
  - 忠实度（Faithfulness）
  - 答案相关性（Answer Relevancy）
  - 上下文精确度（Context Precision）
  - 上下文召回率（Context Recall）

## 🏗️ 系统架构

```
┌─────────────────────────────────────────────────────────┐
│                    RecipeRAGSystem                       │
└─────────────────────────────────────────────────────────┘
                            │
        ┌───────────────────┼───────────────────┐
        │                   │                   │
┌───────▼────────┐  ┌──────▼──────┐  ┌────────▼────────┐
│ DataPreparation│  │   Index     │  │   Generation    │
│    Module       │  │ Construction│  │  Integration     │
│                 │  │   Module    │  │     Module      │
└───────┬────────┘  └──────┬──────┘  └────────┬────────┘
        │                   │                   │
        └───────────────────┼───────────────────┘
                            │
                ┌───────────▼───────────┐
                │  RetrievalOptimization│
                │       Module          │
                │                       │
                │  • Hybrid Search      │
                │  • RRF Fusion         │
                │  • Cross-Encoder      │
                └───────────────────────┘
```

### 模块说明

- **DataPreparationModule**：数据加载、清洗、Markdown结构感知分块
- **IndexConstructionModule**：向量索引构建和管理
- **RetrievalOptimizationModule**：混合检索、重排序优化
- **QueryProcessor**：查询扩展和改写
- **PostProcessor**：上下文压缩等后处理
- **GenerationIntegrationModule**：LLM集成和回答生成
- **RAGEvaluationModule**：系统性能评估

## 📋 环境要求

- Python >= 3.8
- 8GB+ RAM（推荐16GB）
- 网络连接（用于下载模型和API调用）

## 🚀 快速开始

### 1. 安装依赖

```bash
# 克隆项目
git clone <your-repo-url>
cd rag-optimization

# 创建虚拟环境（推荐）
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# 安装依赖
pip install -r requirements.txt
```

### 2. 配置环境变量

```bash
# 复制环境变量模板
cp .env.example .env

# 编辑 .env 文件，填入您的 DeepSeek API Key
# DEEPSEEK_API_KEY=your_actual_api_key
```

### 3. 准备数据

将您的Markdown格式食谱文件放置在 `data/` 目录下。系统支持以下目录结构：

```
data/
├── meat_dish/          # 荤菜
│   ├── 宫保鸡丁.md
│   └── 红烧肉.md
├── vegetable_dish/     # 素菜
│   └── 清炒时蔬.md
├── soup/               # 汤品
└── ...
```

**数据格式要求**：
- 文件格式：Markdown (.md)
- 支持Markdown标题结构（#、##、###）
- 系统会自动从文件路径提取分类信息
- 难度信息可通过文档内容中的星号（★）标记识别

### 4. 配置系统

编辑 `config.py` 文件，根据需要调整配置：

```python
from config import RAGConfig

# 创建自定义配置
config = RAGConfig(
    data_path="./data/cook",        # 数据路径
    embedding_model="BAAI/bge-small-zh-v1.5",  # 嵌入模型
    llm_model="deepseek-chat",       # LLM模型
    top_k=3,                         # 返回文档数量
    enable_reranker=True,            # 启用重排序
    temperature=0.1                  # 生成温度
)
```

### 5. 运行系统

#### 交互式问答

```bash
python main.py
```

系统会自动：
1. 初始化所有模块
2. 构建或加载向量索引
3. 进入交互式问答模式

#### 评估系统性能

```bash
python run_evaluation.py
```

这将运行RAGAS评估，生成详细的性能报告。

## 📖 使用示例

### 基础使用

```python
from main import RecipeRAGSystem
from config import RAGConfig

# 创建系统实例
rag_system = RecipeRAGSystem()

# 初始化系统
rag_system.initialize_system()

# 构建知识库
rag_system.build_knowledge_base()

# 提问
answer = rag_system.ask_question("宫保鸡丁怎么做？")
print(answer)
```

### 流式输出

```python
# 流式生成回答
for chunk in rag_system.ask_question("红烧肉需要什么食材？", stream=True):
    print(chunk, end="", flush=True)
```

### 按分类搜索

```python
# 搜索素菜
dishes = rag_system.search_by_category("素菜", query="简单")
print(dishes)
```

### 自定义配置

```python
from config import RAGConfig

# 创建自定义配置
custom_config = RAGConfig(
    data_path="./my_data",
    top_k=5,
    enable_reranker=True,
    enable_query_expansion=True,
    query_expansion_type="multi_query"
)

rag_system = RecipeRAGSystem(config=custom_config)
```

## 🔧 配置说明

### 主要配置参数

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `data_path` | 数据文件夹路径 | `"./data/cook"` |
| `embedding_model` | 嵌入模型名称 | `"BAAI/bge-small-zh-v1.5"` |
| `llm_model` | LLM模型名称 | `"deepseek-chat"` |
| `reranker_model` | 重排序模型 | `"BAAI/bge-reranker-v2-m3"` |
| `top_k` | 返回文档数量 | `3` |
| `enable_reranker` | 启用重排序 | `True` |
| `enable_query_expansion` | 启用查询扩展 | `False` |
| `temperature` | 生成温度 | `0.1` |

### 检索配置

- `vector_top_k`: 向量检索候选数（默认：25）
- `bm25_top_k`: BM25检索候选数（默认：25）
- `rrf_k`: RRF平滑参数（默认：60）

## 📊 评估指标

系统使用RAGAS框架进行评估，主要指标包括：

- **忠实度（Faithfulness）**：答案是否基于检索到的上下文
- **答案相关性（Answer Relevancy）**：答案是否回答了用户问题
- **上下文精确度（Context Precision）**：检索到的上下文是否相关
- **上下文召回率（Context Recall）**：是否检索到所有相关信息

评估结果会保存在 `eval_results/` 目录下。

## 🛠️ 高级功能

### 查询扩展

启用查询扩展可以提升检索效果：

```python
config = RAGConfig(
    enable_query_expansion=True,
    query_expansion_type="multi_query",  # 或 "hyde"
    num_expanded_queries=3
)
```

### 上下文压缩

对于长文档，可以启用上下文压缩：

```python
config = RAGConfig(
    enable_compression=True
)
```

### 元数据过滤

系统支持按分类和难度过滤：

```python
# 在查询中自动识别过滤条件
answer = rag_system.ask_question("有什么简单的素菜推荐？")
# 系统会自动应用：category="素菜", difficulty="简单"
```

## 📁 项目结构

```
rag-optimization/
├── rag_modules/              # 核心模块
│   ├── __init__.py
│   ├── data_preparation.py   # 数据准备
│   ├── index_construction.py # 索引构建
│   ├── query_processing.py   # 查询处理
│   ├── retrieval_optimization.py  # 检索优化
│   ├── post_processing.py    # 后处理
│   ├── generation_integration.py   # 生成集成
│   └── evaluation.py         # 评估模块
├── main.py                   # 主程序
├── config.py                 # 配置文件
├── run_evaluation.py         # 评估脚本
├── requirements.txt          # 依赖列表
├── .env.example              # 环境变量模板
├── .gitignore                # Git忽略文件
└── README.md                 # 本文档
```

## 🤝 贡献

欢迎提交Issue和Pull Request！

## 📝 许可证

[请根据实际情况填写]

## 🙏 致谢

- [LangChain](https://github.com/langchain-ai/langchain) - LLM应用开发框架
- [RAGAS](https://github.com/explodinggradients/ragas) - RAG评估框架
- [BAAI](https://github.com/FlagOpen/FlagEmbedding) - 优秀的嵌入和重排序模型
- [DeepSeek](https://www.deepseek.com/) - 强大的中文LLM

## 📮 联系方式

如有问题或建议，请通过Issue联系。

---

**注意**：首次运行需要下载模型，请确保网络连接正常。模型会自动缓存，后续运行无需重新下载。

