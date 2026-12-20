---
type: 入口页
status: 已发布
level: 通用
topic:
  - RAG
  - 科研
  - 面试求职
---

# GraphRAG Papers

把图结构用于检索增强生成的论文：图怎么建、什么时候值得用图。本目录的 PDF 是论文中文译本，原文以论文链接为准。

> 论文链接与代码库最近核验：2026-12-20（arXiv 原文与 GitHub README；未运行代码）

## 图索引方法

### AtomicRAG（2026.02）

**AtomicRAG: Atom-Entity Graphs for Retrieval-Augmented Generation**

- **论文链接**：https://arxiv.org/abs/2604.20844
- **代码库**：https://github.com/7HHHHH/AtomicRAG
- **核心内容**：不再以文本块为知识单元，而是拆成自包含的“知识原子”；实体之间的边只表示有没有关系，避免三元组关系抽取出错带来的推理路径缺失；检索时结合个性化 PageRank 与相关性过滤，在 5 个公开基准上检索准确率和推理鲁棒性优于强 RAG 基线
- **适合场景**：理解 GraphRAG 的索引粒度取舍；回答“文本块和三元组各有什么问题”
- **本地文件**：[AtomicRAG.pdf](./AtomicRAG.pdf)

## 评测与选型

### RAGSearch：还需要 GraphRAG 吗？（纽约大学上海，2026.04）

**Do We Still Need GraphRAG? Benchmarking RAG and GraphRAG for Agentic Search Systems**

- **论文链接**：https://arxiv.org/abs/2604.09666
- **代码库**：https://github.com/FanDongzhe123/RAGSearch
- **核心内容**：提出 RAGSearch 基准，在统一模型、检索预算和推理协议下，比较 Agentic Search（含免训练和 RL 训练两种）配合稠密 RAG 与 GraphRAG 的效果，并报告离线预处理成本、在线效率和稳定性。结论：Agentic Search 显著提升稠密 RAG，缩小了与 GraphRAG 的差距（RL 设置下尤其明显）；复杂多跳推理上 GraphRAG 仍有优势，离线成本摊薄后搜索行为也更稳定
- **适合场景**：做 RAG 系统选型；面试中回答“有了 Agentic Search 还要不要上 GraphRAG”
- **本地文件**：[我们是否仍需要 GraphRAG？针对智能体搜索系统的 RAG 与 GraphRAG 基准测试.pdf](./%E6%88%91%E4%BB%AC%E6%98%AF%E5%90%A6%E4%BB%8D%E9%9C%80%E8%A6%81%20GraphRAG%EF%BC%9F%E9%92%88%E5%AF%B9%E6%99%BA%E8%83%BD%E4%BD%93%E6%90%9C%E7%B4%A2%E7%B3%BB%E7%BB%9F%E7%9A%84%20RAG%20%E4%B8%8E%20GraphRAG%20%E5%9F%BA%E5%87%86%E6%B5%8B%E8%AF%95.pdf)

## 相关阅读

- [Agentic RAG 论文汇总](../agentic_rag/README.md)

---

**👉 返回**：[RAG Papers](../README.md)

---

<!-- AUTO-GENERATED-CONTENT:START -->
## 完整内容索引

<!-- 下表由元数据生成，请勿手工编辑。 -->

| 文档 | 类型 | 状态 | 难度 | 主题 |
|:---|:---|:---|:---|:---|
| 暂无已发布内容 | — | — | — | — |
<!-- AUTO-GENERATED-CONTENT:END -->
