````markdown
# 🥘 RAG 食谱问答系统 (高性能优化版)

这是一个专门针对**中文食谱问答场景**深度优化的检索增强生成（RAG）系统。不同于普通的 RAG demo，本系统在**检索精度**、**生成可信度**和**多轮对话体验**上进行了针对性的架构升级，旨在解决“幻觉”问题并提供专家级的烹饪咨询。

---

## 🚀 核心架构与深度优化

本系统在标准 RAG 流程的基础上，重点增强了以下两个阶段的处理能力：

### 1. 🔍 检索模块增强 (Deep Retrieval Optimization)

为了确保送入 LLM 的上下文是最精准的，我们构建了一个多阶段的检索管道：

* **Cross-Encoder 精确重排序 (关键特性)**
    * **机制**：在 RRF 融合检索之后，引入深度学习模型（`BAAI/bge-reranker-v2-m3`）对 Top-N 候选文档进行二次语义精排。
    * **效果**：相比单纯的向量距离，Cross-Encoder 能精准捕捉查询与文档间的细微语义联系，极大地提高了最终结果的精确度（Precision）。
* **元数据预过滤 (Pre-filtering)**
    * **机制**：摒弃低效的“后过滤”模式，采用“预过滤”策略。在检索执行前，根据查询意图自动解析出分类（如“素菜”）和难度（如“简单”）标签。
    * **效果**：在检索阶段即缩小搜索范围，显著提升检索效率和召回率，避免计算资源浪费。
* **智能查询扩展 (Query Expansion)**
    * **机制**：利用 LLM 将用户模糊的提问（如“好吃的肉”）转化为多个具体的搜索查询，或通过 HyDE 生成假设性文档。
    * **效果**：扩大召回范围，有效解决用户提问含糊不清或过于宽泛导致漏搜的问题。
* **上下文压缩 (Contextual Compression) [可选]**
    * **机制**：使用 `LLMChainExtractor` 对召回的长文档进行摘要，剔除与问题无关的冗余句子。
    * **效果**：降低 LLM 上下文窗口占用成本，减少干扰信息，让模型更聚焦于核心食谱步骤。

### 2. 🛡️ 生成模块增强 (Trustworthy Generation)

为了提升用户体验并彻底解决信任危机，我们在生成端实施了严格的控制：

* **行内引用与来源标注 (Inline Citation)**
    * **机制**：强制 LLM 在输出的关键步骤或食材后标注来源，例如：*“鸡肉需腌制10分钟 [来源: 宫保鸡丁.md]”*。
    * **效果**：实现“言必有据”，用户可直接追溯信息源头，极大增强了回答的可信度。
* **严格的防幻觉约束 (Anti-Hallucination)**
    * **机制**：精心设计的 System Prompt 包含否定约束，明确要求模型在信息不足时拒绝回答，而非编造事实。
    * **效果**：从根本上降低了食谱步骤被篡改或无中生有的风险。
* **智能查询路由与重写 (Routing & Rewriting)**
    * **机制**：首先对用户查询进行意图分类（List推荐/Detail详情/General闲聊），并利用 LLM 重写查询以适应检索器。
    * **效果**：针对不同意图提供结构化的回答模板，交互更智能。
* **多轮对话记忆 (Chat Memory)**
    * **机制**：完整的会话历史管理。
    * **效果**：支持*“那这道菜难做吗？”*等指代性追问，系统能理解上下文语境。

---

## 🏗️ 系统流水线

```mermaid
graph TD
    User[用户提问] --> Router{查询路由 & 重写}
    
    %% 检索分支
    Router -->|知识查询| Filter[元数据预过滤]
    Filter --> Expand[查询扩展]
    Expand --> Hybrid[混合检索 (Vector + BM25)]
    Hybrid --> RRF[RRF 融合排序]
    RRF --> Rerank[Cross-Encoder 重排序]
    Rerank --> Compress[上下文压缩 (可选)]
    
    %% 生成分支
    Compress --> Prompt[构建结构化 Prompt]
    Router -->|对话历史| Prompt
    Prompt --> LLM[DeepSeek LLM]
    LLM --> Answer[带引用的流式回答]
````

## 📊 评估体系 (RAGAS)

本项目集成 **RAGAS** 框架，对系统进行量化评估，重点关注以下指标：

1.  **Faithfulness (忠实度)**: 确保回答中的每一句话都能在检索到的食谱中找到依据，杜绝幻觉。
2.  **Answer Relevancy (答案相关性)**: 评估回答是否直接解决了用户的烹饪疑问。
3.  **Context Precision (上下文精确度)**: 衡量 Cross-Encoder 重排序后，Top-K 文档中包含正确答案的比例。
4.  **Context Recall (上下文召回率)**: 衡量检索系统是否找全了回答问题所需的所有步骤或食材。

## 🛠️ 快速开始

### 1\. 环境准备

```bash
# 克隆仓库
git clone <your-repo-url>
cd recipe-rag-optimized

# 安装依赖
pip install -r requirements.txt

# 配置环境变量
cp .env.example .env
# 在 .env 中填入 DEEPSEEK_API_KEY
```

### 2\. 数据准备

将 Markdown 食谱放入 `data/` 目录。系统支持自动从路径提取元数据：

```text
data/
├── 川菜/
│   └── 宫保鸡丁.md  <-- 自动打标: category=川菜
├── 汤羹/
│   └── 西湖牛肉羹.md
```

### 3\. 配置与运行

在 `config.py` 中调整核心参数：

```python
config = RAGConfig(
    enable_reranker=True,      # 开启 Cross-Encoder (强烈推荐)
    reranker_model="BAAI/bge-reranker-v2-m3",
    enable_query_expansion=True, # 开启查询扩展
    enable_pre_filtering=True,   # 开启预过滤
    top_k=5                      # 最终送入 LLM 的文档数
)
```

**启动交互式问答：**

```bash
python main.py
```

**运行评估脚本：**

```bash
python run_evaluation.py
```

## 📝 典型用例

### 场景一：模糊查询与推荐

> **用户**：“我想吃点简单的辣味菜。”
> **系统**：
>
> 1.  **预过滤**：识别 `difficulty="简单"`。
> 2.  **扩展**：查询扩展为“简单的辣味肉类食谱”、“简单的辣味素菜做法”。
> 3.  **回答**：推荐“麻婆豆腐”和“辣子鸡丁”，并简述理由。

### 场景二：精准追问与引用

> **用户**：“宫保鸡丁的鸡肉怎么处理？”
> **系统**：
>
> 1.  **重排序**：将《宫保鸡丁》文档排在首位。
> 2.  **回答**：“鸡肉需要切成1.5cm见方的小丁，并加入料酒、生抽腌制15分钟 **[来源: 宫保鸡丁.md]**。”

-----

## 🤝 贡献与致谢

  * Embeddings & Reranker: [BAAI/BGE](https://github.com/FlagOpen/FlagEmbedding)
  * LLM: [DeepSeek](https://www.deepseek.com/)
  * Evaluation: [RAGAS](https://github.com/explodinggradients/ragas)

<!-- end list -->

```
```