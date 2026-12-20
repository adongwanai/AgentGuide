---
type: 入口页
status: 已发布
level: 通用
topic:
  - Agent
  - 科研
---

# Data Synthesis Papers

用大模型合成训练、评测数据的论文与报告：怎么造数据，以及怎么判断造出来的数据好不好。本目录的 PDF 是论文中文译本或行业报告，原文以论文链接为准。

> 论文链接与代码库最近核验：2026-12-20（arXiv 原文与 GitHub README；未运行代码）

## 数据合成框架

### DataFlow（北京大学等，2025.12）

**DataFlow: An LLM-Driven Framework for Unified Data Preparation and Workflow Automation in the Era of Data-Centric AI**

- **论文链接**：https://arxiv.org/abs/2512.16676
- **代码库**：https://github.com/OpenDCAI/DataFlow
- **核心内容**：把数据准备做成 PyTorch 风格的流水线 API，提供近 200 个可复用算子，覆盖文本、数学推理、代码、Text-to-SQL、Agentic RAG、知识抽取 6 类流水线；DataFlow-Agent 可以把自然语言需求自动编排成流水线
- **适合场景**：搭建 SFT / RL 数据合成流水线；面试中回答“训练数据怎么造、怎么复现”
- **本地文件**：[DataFlow 大模型数据合成框架.pdf](./DataFlow%20%E5%A4%A7%E6%A8%A1%E5%9E%8B%E6%95%B0%E6%8D%AE%E5%90%88%E6%88%90%E6%A1%86%E6%9E%B6.pdf)

## 合成数据质量评估

### LLM Data Auditor（休斯顿大学等，2026.01）

**A Survey on Evaluating Quality and Trustworthiness in LLM-Generated Data**

- **论文链接**：https://arxiv.org/abs/2601.17717
- **代码库**：https://github.com/KaituoZhang/Awesome-LLM-Data-Generation （论文配套的资源列表）
- **核心内容**：梳理大模型生成 6 种模态数据的方法，从“质量”和“可信度”两个维度给合成数据的内在评估指标分类，把评估重心从下游任务表现转到数据本身，并指出现有评估实践的不足
- **适合场景**：设计合成数据的质检指标；回答“合成数据怎么评估、有哪些风险”
- **本地文件**：[基于指标的合成数据质量与可信度评估综述.pdf](./%E5%9F%BA%E4%BA%8E%E6%8C%87%E6%A0%87%E7%9A%84%E5%90%88%E6%88%90%E6%95%B0%E6%8D%AE%E8%B4%A8%E9%87%8F%E4%B8%8E%E5%8F%AF%E4%BF%A1%E5%BA%A6%E8%AF%84%E4%BC%B0%E7%BB%BC%E8%BF%B0.pdf)

## 行业报告

### 2025 年中国合成数据解决方案发展洞察（弗若斯特沙利文，2025.09）

- **核心内容**：合成数据解决方案的发展历程、技术路径、产业链与市场规模，以及在自动驾驶、具身智能、工业场景的应用
- **适合场景**：了解合成数据的产业格局与落地场景（行业报告，市场数字以原报告为准）
- **本地文件**：[2025年中国合成数据解决方案发展洞察(1).pdf](./2025%E5%B9%B4%E4%B8%AD%E5%9B%BD%E5%90%88%E6%88%90%E6%95%B0%E6%8D%AE%E8%A7%A3%E5%86%B3%E6%96%B9%E6%A1%88%E5%8F%91%E5%B1%95%E6%B4%9E%E5%AF%9F%281%29.pdf)

## 相关阅读

- [大模型洗数据与数据合成实战指南](../../../../docs/02-tech-stack/30-llm-data-cleaning-and-synthesis-guide.md)

---

**👉 返回**：[Agent Papers](../README.md) ｜ [Agent 资源总览](../../README.md)

---

<!-- AUTO-GENERATED-CONTENT:START -->
## 完整内容索引

<!-- 下表由元数据生成，请勿手工编辑。 -->

| 文档 | 类型 | 状态 | 难度 | 主题 |
|:---|:---|:---|:---|:---|
| 暂无已发布内容 | — | — | — | — |
<!-- AUTO-GENERATED-CONTENT:END -->
