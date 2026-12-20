---
type: 入口页
status: 已发布
level: 通用
topic:
  - RAG
  - 科研
  - 多模态
---

# Multimodal RAG Papers

检索对象包含图像、视频等视觉信息的检索增强生成论文。本目录的 PDF 是论文中文译本，原文以论文链接为准。

> 论文链接与代码库最近核验：2026-12-20（arXiv 原文与 GitHub README；未运行代码）

## 多模态记忆与上下文管理

### VimRAG（阿里通义实验室，2026.02）

**VimRAG: Navigating Massive Visual Context in Retrieval-Augmented Generation via Multimodal Memory Graph**

- **论文链接**：https://arxiv.org/abs/2602.12735
- **代码库**：https://github.com/Alibaba-NLP/VRAG
- **核心内容**：把多轮检索推理过程组织成动态有向无环图，作为智能体的多模态记忆；按节点在图中的位置评估重要性，给关键证据分配高分辨率视觉 token，压缩或丢弃冗余线索；训练上用图引导的策略优化，剪掉冗余动作对应的节点，把步骤级有效性和轨迹级奖励分开，实现更细的信用分配
- **适合场景**：处理“信息稀疏但 token 密集”的图像、视频检索；理解多模态 Agent 的上下文管理
- **本地文件**：[VimRAG 通过多模态记忆图在检索增强生成中导航大规模视觉上下文.pdf](./VimRAG%20%E9%80%9A%E8%BF%87%E5%A4%9A%E6%A8%A1%E6%80%81%E8%AE%B0%E5%BF%86%E5%9B%BE%E5%9C%A8%E6%A3%80%E7%B4%A2%E5%A2%9E%E5%BC%BA%E7%94%9F%E6%88%90%E4%B8%AD%E5%AF%BC%E8%88%AA%E5%A4%A7%E8%A7%84%E6%A8%A1%E8%A7%86%E8%A7%89%E4%B8%8A%E4%B8%8B%E6%96%87.pdf)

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
