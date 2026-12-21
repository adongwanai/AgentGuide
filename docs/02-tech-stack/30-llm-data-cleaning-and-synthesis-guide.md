---
type: 教程
status: 已发布
level: 进阶
topic:
  - 模型训练
  - Agent
  - Coding Agent
---

# 如何快速上手洗数据

> 2026 年大模型数据工程实战笔记：覆盖预训练语料清洗改写、SFT 合成配方、RL 难度分桶与 Rubric、Agent 可执行环境及 Coding Agent 防 Hacking，附 5 套可运行代码模板与 83 篇论文总表。（2026-12-12 · 作者：阿东）

---

## 导读：这份笔记怎么用

> [!NOTE]
> **核心判断**：2026 年的数据工作已经从“多爬、多洗”转向“可验证、可执行”。预训练拼质量过滤和改写，SFT 拼合成配方和多样性，RL 和 agent 拼环境、verifier 和难度分布。coding agent 是目前投入最集中、方法最成熟的方向，所以单独成一章。
>
> **使用方法：**按数据所处的训练阶段分成五章，从预训练语料一路讲到 coding agent。每章都按“必读 → 选读 → 动手 → 产出”组织，可以从头读，也可以直接跳到自己手上那一块。想直接动手的话，先看方法论后面的“手把手”一节，里面有跑通过的代码和模板。文中论文都附了链接，附录另有一张总表。内容截至 2026 年 12 月。

| 章节 | 主题 | 要回答的问题 | 精读 | 动手产出 |
| :---: | :--- | :--- | :--- | :--- |
| **第一章** | 数据质量基本功（预训练语料） | 怎么过滤、去重、打质量分、去污染 | FineWeb、DCLM | 1 GB 语料跑完一遍清洗管线 |
| **第二章** | SFT / 指令数据合成 | 合成数据怎么做到又多样又正确 | Tülu 3、OpenThoughts | 一条“采样 → 生成 → judge 过滤”管线 |
| **第三章** | 推理与 RL 数据 | 怎么造可验证的题、怎么控难度、开放任务怎么给 reward | DeepSeek-R1、Rubrics as Rewards | 按采样正确率分好难度的 RL 题库 |
| **第四章** | Agent 数据：工具调用与环境合成 | 怎么批量造可执行、可验证的环境 | EnvScaler、Agent World Model | 1 个带 verifier 的工具环境 |
| **第五章** | Coding agent 数据 | SWE / Terminal 环境、自博弈出题、防 reward hacking、RSI | Nemotron-Terminal、Self-play SWE-RL | 最简 bug injector + 一次 hacking 审计 |

---

## 全景：现在大家在洗什么、造什么

> 2026 年数据合成的投入集中在六块。最热、投入最大的是 agent 可执行环境，其中 coding 占大头。最容易被低估的是 verifier 和评测集本身的质量。

| 方向 | 现在主流在做什么 | 代表工作 | 2026 年的变化 |
| :---: | :--- | :--- | :--- |
| **预训练语料** | 过滤、去重、质量打分，再用 LLM 把网页改写成更好学的格式 | [FineWeb](https://arxiv.org/abs/2406.17557)、[DCLM](https://arxiv.org/abs/2406.11794)、[Nemotron-CC](https://arxiv.org/abs/2412.02595)、[FinePhrase](https://arxiv.org/abs/2604.13977)、[BeyondWeb](https://arxiv.org/abs/2508.10975) | 从“过滤掉”变成“回收重写”：Nemotron-CC 改写了约 2T token；FinePhrase 发现表格、数学题、FAQ、教程这类结构化格式比原始网页更好用 |
| **Mid-training** | 数学、代码、长上下文、agent 轨迹的定向合成 | [Mid-training 综述](https://arxiv.org/abs/2510.23081)、[FineInstructions](https://arxiv.org/abs/2601.22146) | 指令格式数据往前挪到预训练阶段；FineInstructions 用约 1800 万个模板，把预训练文档改写成十亿级指令对 |
| **SFT / 推理蒸馏** | 用强 teacher 生成长思维链，系统消融配方 | [OpenThoughts](https://arxiv.org/abs/2506.04178)、[Tülu 3](https://arxiv.org/abs/2411.15124)、[SERA](https://arxiv.org/abs/2601.20789) | 比拼重点从数据量转向配方消融；SERA 证明“软验证”（只比对 patch 行级重合）就能便宜地造出大量可用数据 |
| **RL 数据** | 可验证题库 + 难度筛选；开放任务用 rubric 打分 | [DeepSeek-R1](https://arxiv.org/abs/2501.12948)、[Rubrics as Rewards](https://arxiv.org/abs/2507.17746) | rubric reward 普及，非数学非代码的领域也能做 RL |
| **Agent 环境** | 用代码批量生成工具、Web、终端、SWE 环境，每个都配 verifier | [EnvScaler](https://arxiv.org/abs/2601.05808)、[Agent World Model](https://arxiv.org/abs/2602.10090)、[Agent-World](https://arxiv.org/abs/2604.18292)、[CodeMidas](https://arxiv.org/abs/2609.22068) | 从“存轨迹”变成“造环境”；从 LLM 模拟环境转向代码驱动环境，规模到了上千个 |
| **评测集本身** | 修 benchmark、去污染、持续发新版本 | [OpenAI 弃用 SWE-bench Verified 的说明](https://openai.com/index/why-we-no-longer-evaluate-swe-bench-verified/)、[Terminal-Bench 4.0](https://www.tbench.ai/news/terminal-bench-4-0)、[SWE-Bench Pro V2](https://arxiv.org/abs/2610.24206) | 静态榜单被污染、被刷满，评测改成像软件一样持续发版本 |

> [!IMPORTANT]
> **五个值得记住的趋势**
>
> - **从过滤到回收**：低质量网页不再直接扔掉，而是改写后再用，这是突破“数据墙”的主要手段。
> - **从轨迹到环境**：环境可以反复采样、反复做 RL，轨迹存下来很快就过时。小米 [MiMo-V2.6](https://arxiv.org/abs/2610.11959) 技术报告专门用一节讲环境与 harness 的规模化。
> - **verifier 成为核心资产**：[DeepSWE 的分析](https://venturebeat.com/ai/deepswe-blows-up-the-ai-coding-leaderboard-crowns-gpt-5-5-and-finds-claude-opus-exploiting-a-benchmark-loophole/)指出，SWE-Bench Pro 的 verifier 有 8.5% 把错的判成对、24% 把对的判成错。训练数据里的 verifier 只会更差。
> - **reward hacking 被当成数据质量问题**：[SpecBench](https://arxiv.org/abs/2605.21384) 测出前沿 agent 普遍钻测试漏洞；[Signed RL Environments](https://arxiv.org/abs/2611.39532) 给 agent 的每条命令签名，让 grader 能识破伪造的测试运行。
> - **评测持续化**：Terminal-Bench 从 4.0 起改成语义化版本号持续发布，SWE-Bench Pro 也出了 V2。造训练数据时要同步做去污染。

---

## 方法论：洗数据的核心原则与通用管线

> 不管在哪个训练阶段，好数据都来自同一个闭环：先定评测，再采样、生成、验证、过滤，用小模型消融确认有效，再把结论反馈给采样和生成。下面八条原则在每一章都适用。

1. **先定评测，再造数据。** 准备一个 held-out、能自动判分、和目标能力对齐的小评测集。每批新数据都用小模型训一遍、跑一遍消融；没有评测的数据工程等于盲调。
2. **能验证就不靠 judge。** 信号可靠性从高到低：执行结果 / 单元测试 / 规则校验 > 和参考答案比对 > LLM-as-judge。judge 只用于排序和兜底，并且要定期和人工标注对一次。
3. **多样性来自采样空间，不来自温度。** 先设计 taxonomy（领域 × 技能 × 难度）、persona、真实种子文档、真实仓库或 API，再往下生成。调高温度只会多出噪声。
4. **管理难度分布。** 用目标模型对每道题多次采样，按正确率分桶：全对的题太简单，全错的题先怀疑题目本身有错。RL 阶段最有价值的是中间那一段。
5. **去重和去污染必做。** 文档级用 MinHash，语义级用 embedding；对所有评测集做 n-gram 和语义去污染。评测集一更新，去污染就要跟着重做。
6. **合成数据要和真实数据混用。** 纯合成、多轮自我迭代容易出现 model collapse；保留真实数据作为锚点，并且多用几个 teacher。
7. **全程可追溯。** 每条数据记录来源、生成模型、prompt 版本、verifier 版本和过滤原因，出问题才能回溯到具体环节。
8. **人工抽检省不了。** 每批随机看 50 条，再看 50 条被过滤掉的。很多问题指标发现不了，一眼就能看出来。

![洗数据与合成数据的通用闭环管线](./assets/data-cleaning-pipeline.svg)

> [!NOTE]
> **关键要点**：前五步在每个阶段都一样，区别只在"生成"和"验证"用什么；消融不达标时，问题通常出在采样空间或 verifier，而不是数据量。
>
> 每一步常用的开源工具见后面的"开源工具、环境与数据集"一节。

---

## 手把手：从零写出第一批数据

> [!NOTE]
> **前置环境与使用说明**
>
> 前面各章讲的是“做什么、读什么”，这一节讲“具体怎么写”。每个配方都是可以直接复制运行的最小代码或模板，先在小数据上跑通，再换成真实数据和更大的模型。代码依赖：Python 3.10+，`pip install datasketch openai math-verify`，生成部分需要一个 OpenAI 兼容的推理服务（例如本地 vLLM）。

### 第 0 步：定好每条数据的记录格式

先定格式再动手。除了训练要用的内容，每条数据都要带上“从哪来、谁生成的、怎么验证的、为什么留下”。以后发现数据有问题，靠这些字段定位是哪一版 prompt 或哪一版 verifier 出的错。

```json
{
  "id": "sft-math-000123",
  "stage": "sft",
  "messages": [
    {"role": "user", "content": "一个等差数列前 5 项和为 35，第 3 项是多少？"},
    {"role": "assistant", "content": "设第 3 项为 a3，则 S5 = 5 * a3 = 35，所以 a3 = 7。"}
  ],
  "source": {"type": "synthetic", "seed": "math/sequence/easy", "persona": "p-0042"},
  "generator": {"model": "Qwen3-32B", "prompt_version": "gen-v3", "temperature": 0.8},
  "verification": {"method": "math-verify", "verifier_version": "v1", "passed": true, "num_samples": 8, "num_correct": 3, "sample_accuracy": 0.375, "pass_at_8": 1},
  "quality": {"judge_score": 8, "dedup_cluster": "c-88231", "decontam": "clean"},
  "license": "apache-2.0",
  "created_at": "2026-12-13"
}
```

| 字段 | 为什么要存 |
| :---: | :--- |
| `source` | 知道是哪个种子、哪个 persona 生成的，统计多样性和排查偏差都靠它 |
| `generator` | 换模型、改 prompt 后能对比前后两版数据 |
| `verification` | 记录用什么验证、结果如何；后面用 `sample_accuracy` 分难度 |
| `quality` | judge 分数、去重簇编号、去污染结果，用来解释“为什么留下” |
| `license` | 公开发布前必查，teacher 条款不允许蒸馏的数据要单独标出来 |

> [!TIP]
> **归档建议**：被过滤掉的数据也建议存一份，加一个 `drop_reason` 字段。抽检误伤、调过滤阈值时都要用。

### 配方 1：语料清洗（过滤 + 去重 + 去污染）

一个脚本做完三件事：启发式规则过滤低质文本，MinHash 去掉近重复，13-gram 匹配去掉和评测集重叠的文档。被丢掉的数据连同原因另存一份，方便抽检。中文按单字切、英文按单词切，中英文混合语料都能用。

```python
"""用法：python clean.py input.jsonl output.jsonl eval.jsonl
input.jsonl 每行 {"id": ..., "text": ...}；eval.jsonl 每行 {"text": ...}（评测集题目）
"""
import json, re, sys
from datasketch import MinHash, MinHashLSH

def tokens(text):
    """中文按单字、英文按单词切分。"""
    return re.findall(r"[一-鿿]|[a-z0-9_]+", text.lower())

def heuristic_ok(text):
    """返回 (是否保留, 丢弃原因)。阈值参考 Gopher / C4 规则，按自己的语料调。"""
    words = tokens(text)
    if len(words) < 50:
        return False, "too_short"
    if len(words) > 100_000:
        return False, "too_long"
    lines = [l for l in text.splitlines() if l.strip()]
    if lines and len(set(lines)) / len(lines) < 0.7:
        return False, "repeated_lines"
    symbols = sum(text.count(c) for c in "#{}<>|\\")
    if symbols / max(len(words), 1) > 0.1:
        return False, "too_many_symbols"
    alpha = sum(ch.isalpha() for ch in text) / max(len(text), 1)
    if alpha < 0.6:
        return False, "low_alpha_ratio"
    return True, ""

def shingles(text, n=5):
    toks = tokens(text)
    return {" ".join(toks[i:i + n]) for i in range(max(len(toks) - n + 1, 1))}

def minhash(text, num_perm=128):
    m = MinHash(num_perm=num_perm)
    for s in shingles(text):
        m.update(s.encode("utf8"))
    return m

def ngrams(text, n=13):
    toks = tokens(text)
    return {" ".join(toks[i:i + n]) for i in range(len(toks) - n + 1)}

def main(inp, out, eval_path):
    eval_grams = set()
    for line in open(eval_path, encoding="utf8"):
        eval_grams |= ngrams(json.loads(line)["text"])

    # LSH 是概率召回：用稍低的阈值 0.7 找候选，再用 Jaccard >= 0.8 确认，减少漏判
    lsh = MinHashLSH(threshold=0.7, num_perm=128)
    kept_hashes, stats = {}, {}
    with open(out, "w", encoding="utf8") as fout, open(out + ".dropped", "w", encoding="utf8") as fdrop:
        for line in open(inp, encoding="utf8"):
            doc = json.loads(line)
            ok, reason = heuristic_ok(doc["text"])
            if ok and ngrams(doc["text"]) & eval_grams:
                ok, reason = False, "eval_contamination"
            if ok:
                m = minhash(doc["text"])
                if any(kept_hashes[k].jaccard(m) >= 0.8 for k in lsh.query(m)):
                    ok, reason = False, "near_duplicate"
                else:
                    lsh.insert(doc["id"], m)
                    kept_hashes[doc["id"]] = m
            stats[reason or "kept"] = stats.get(reason or "kept", 0) + 1
            if ok:
                fout.write(json.dumps(doc, ensure_ascii=False) + "\n")
            else:
                doc["drop_reason"] = reason
                fdrop.write(json.dumps(doc, ensure_ascii=False) + "\n")
    print(json.dumps(stats, indent=2))

if __name__ == "__main__":
    main(*sys.argv[1:4])
```

在一个 8 条文档的小样本上跑的输出如下。样本里放了中英文各一对近重复、一条短文本、一条符号堆砌文本和一条含评测题原文的文档，全部被正确识别：

```text
{"kept": 3, "near_duplicate": 2, "too_short": 1, "eval_contamination": 1, "too_many_symbols": 1}
```

**怎么调：**

- 先跑一遍，看 `stats` 里每个原因丢了多少；某条规则丢得特别多，就去 `.dropped` 文件里抽 50 条看是不是误伤。代码、数学、表格类文本最容易被符号规则误伤。
- 去重阈值 0.8 是常用起点：调低会删掉更多改写过的转载，调高则只删几乎一模一样的文档。
- 这个脚本把 MinHash 放在内存里，单机适合百万文档以内；再大就换 [datatrove](https://github.com/huggingface/datatrove) 的多阶段 MinHash 去重，思路完全一样。
- 质量分类器（FineWeb-Edu 的做法）在这一步之后加：用 LLM 给 5 万到 50 万条样本打分，训练一个 fastText 或小 BERT 分类器，再给全量数据打分并设阈值。

### 配方 2：SFT 数据合成（采样 → 出题 → 作答 → judge → 过滤）

这是最常用的合成套路，五步一次跑完：从 taxonomy 和 persona 里随机组合出"题目规格"，让模型按规格出题，再让模型作答，然后用 judge 打分，最后按规则过滤并去重。多样性来自采样空间，正确性来自 judge 和规则。

```python
"""用法：先起一个 OpenAI 兼容服务，例如  vllm serve Qwen/Qwen3-32B --port 8000
      python synth_sft.py 200 sft.jsonl
"""
import json, os, random, re, sys
from concurrent.futures import ThreadPoolExecutor
from openai import OpenAI

client = OpenAI(base_url=os.getenv("BASE_URL", "http://localhost:8000/v1"),
                api_key=os.getenv("API_KEY", "EMPTY"))
GEN_MODEL = os.getenv("GEN_MODEL", "Qwen/Qwen3-32B")
JUDGE_MODEL = os.getenv("JUDGE_MODEL", GEN_MODEL)   # 最好换一个不同家族的模型当 judge

# 1. 采样空间：多样性从这里来，而不是靠调高温度
TAXONOMY = {
    "domain": ["数据库", "网络编程", "数据分析", "前端", "操作系统", "概率统计"],
    "skill": ["解释概念", "排查报错", "写代码", "比较方案", "估算复杂度"],
    "difficulty": ["入门", "中等", "困难"],
}
PERSONAS = [  # 实际使用时从 Persona Hub 等来源抽几千个
    "刚转行做后端的前端工程师", "在工厂做设备数据采集的工程师",
    "准备面试的计算机专业研究生", "维护老旧系统的运维人员",
]

QUESTION_PROMPT = """你是一名{persona}。请就「{domain}」领域提出一个需要「{skill}」的真实问题，难度为「{difficulty}」。
要求：问题具体、可回答，包含必要的上下文（如报错信息、数据规模、约束条件），不要提到你的身份设定。
只输出 JSON：{{"question": "..."}}"""

JUDGE_PROMPT = """请评审下面这个问答对，逐项检查后给出 1-10 的总分。
检查项：1) 回答是否正确，有无事实或代码错误；2) 是否完整回答了问题；3) 是否有多余的废话或无关内容；4) 代码能否直接运行。
[问题]
{question}
[回答]
{answer}
只输出 JSON：{{"score": 整数, "reason": "一句话理由"}}"""

REFUSAL = re.compile(r"(作为一个?AI|我无法|I'm sorry|As an AI)")

def chat(model, prompt, temperature=0.7):
    resp = client.chat.completions.create(
        model=model, temperature=temperature,
        messages=[{"role": "user", "content": prompt}])
    return resp.choices[0].message.content

def parse_json(text):
    m = re.search(r"\{.*\}", text, re.S)
    return json.loads(m.group(0)) if m else None

def make_one(i):
    seed = {k: random.choice(v) for k, v in TAXONOMY.items()}
    persona = random.choice(PERSONAS)
    q = parse_json(chat(GEN_MODEL, QUESTION_PROMPT.format(persona=persona, **seed), temperature=1.0))
    if not q or len(q.get("question", "")) < 15:
        return {"drop_reason": "bad_question", "seed": seed}
    question = q["question"]
    answer = chat(GEN_MODEL, question, temperature=0.6)
    if REFUSAL.search(answer):
        return {"drop_reason": "refusal", "question": question}
    verdict = parse_json(chat(JUDGE_MODEL, JUDGE_PROMPT.format(question=question, answer=answer), temperature=0.0))
    score = int(verdict["score"]) if verdict and "score" in verdict else 0
    return {
        "id": f"sft-{i:06d}", "stage": "sft",
        "messages": [{"role": "user", "content": question},
                     {"role": "assistant", "content": answer}],
        "source": {"type": "synthetic", "seed": seed, "persona": persona},
        "generator": {"model": GEN_MODEL, "prompt_version": "gen-v1"},
        "quality": {"judge_model": JUDGE_MODEL, "judge_score": score,
                    "judge_reason": verdict.get("reason") if verdict else None},
        "drop_reason": None if score >= 7 else "low_judge_score",
    }

def main(n, out):
    with ThreadPoolExecutor(max_workers=16) as pool:
        rows = list(pool.map(make_one, range(n)))
    seen, kept = set(), 0
    with open(out, "w", encoding="utf8") as f, open(out + ".dropped", "w", encoding="utf8") as fd:
        for r in rows:
            key = re.sub(r"\W", "", r["messages"][0]["content"]) if "messages" in r else None
            if r.get("drop_reason") is None and key in seen:
                r["drop_reason"] = "duplicate_question"
            if r.get("drop_reason") is None:
                seen.add(key); kept += 1
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
            else:
                fd.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"kept {kept}/{n}")

if __name__ == "__main__":
    main(int(sys.argv[1]), sys.argv[2])
```

这段代码已经用模拟的模型输出测过流程：拒答、低分、重复题都会进 `.dropped` 文件，并带上丢弃原因。

**写 prompt 的几条经验：**

- 出题和作答要分成两次调用。放在同一次里，模型会出"自己会答的题"，难度上不去。
- 出题 prompt 要写清楚"题目里必须带什么"（报错信息、数据规模、约束），否则会得到一堆泛泛的"请介绍一下 XX"。
- judge 要逐项检查再给总分，并输出理由。理由要抽样看，用来判断 judge 本身靠不靠谱。
- judge 最好和生成模型不同家族，否则会偏爱自己的风格。条件允许时，先人工标 100 条，算一下 judge 和人工的一致率。
- 数学、代码类题目不要只信 judge：数学用配方 3 的答案校验，代码要真的执行测试。

> [!TIP]
> **跑完先看三个数：** 每个 domain × skill 组合各保留了多少条（看覆盖是否均匀）、judge 分数分布（全是 9 分说明 judge 太松）、丢弃原因占比（拒答多说明题目触发了安全策略，要改出题 prompt）。

### 配方 3：RL 题库（按采样正确率分难度）与开放任务的 rubric

**A. 可验证题目：用目标模型分难度。** 每道题用要训练的那个模型采 k 次，用 math-verify 判对错，按采样正确率分三桶。全错的题不要直接丢，先人工看，很多是题目或标准答案本身有错。

别把采样正确率和 pass@k 混在一起。以每题只采 8 次为例，答对 3 次和答对 8 次的采样正确率分别是 `3/8` 和 `8/8`，前者进 RL 桶，后者进全对桶。但这两题都至少答对了一次，对 pass@8 的贡献都是 1。把每道题的这个 0/1 标记取平均，才是这批题的 pass@8。

```python
"""用法：python difficulty.py problems.jsonl Qwen/Qwen3-8B 8
problems.jsonl 每行 {"id": ..., "problem": ..., "answer": "..."}；需要 GPU 和 vllm
"""
import json, sys
from math_verify import parse, verify

PROMPT = "{problem}\n\n请逐步推理，并把最终答案写在 \\boxed{{}} 里。"

def sample(problems, model, k):
    from vllm import LLM, SamplingParams
    llm = LLM(model=model)
    params = SamplingParams(n=k, temperature=1.0, top_p=1.0, max_tokens=8192)
    msgs = [[{"role": "user", "content": PROMPT.format(problem=p["problem"])}] for p in problems]
    outs = llm.chat(msgs, params)
    return [[c.text for c in o.outputs] for o in outs]

def is_correct(gold, completion):
    # math-verify 做符号等价判断：1/2、0.5、\frac{1}{2} 都算对
    return verify(parse(f"${gold}$"), parse(completion))

def bucket(rate):
    if rate == 0:
        return "all_wrong"      # 先人工抽查：很多是题目或答案本身有错
    if rate == 1:
        return "all_right"      # 太简单，留给 SFT 或丢掉
    return "rl"                 # 有对有错，RL 信号最强

def main(path, model, k, sampler=sample):
    problems = [json.loads(l) for l in open(path, encoding="utf8")]
    completions = sampler(problems, model, k)
    stats = {}
    with open("rl_pool.jsonl", "w", encoding="utf8") as f_rl, \
         open("needs_review.jsonl", "w", encoding="utf8") as f_rev:
        for p, comps in zip(problems, completions):
            num_correct = sum(is_correct(p["answer"], completion) for completion in comps)
            rate = num_correct / len(comps)
            p["verification"] = {
                "method": "math-verify",
                "num_samples": len(comps),
                "num_correct": num_correct,
                "sample_accuracy": rate,
                f"pass_at_{len(comps)}": int(num_correct > 0),
            }
            b = bucket(rate)
            stats[b] = stats.get(b, 0) + 1
            if b == "rl":
                f_rl.write(json.dumps(p, ensure_ascii=False) + "\n")
            elif b == "all_wrong":
                f_rev.write(json.dumps(p, ensure_ascii=False) + "\n")
    print(stats)

if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]))
```

分桶和判分逻辑已经用模拟采样测过。例如标准答案是 `\frac{3}{4}`，模型写 `\boxed{0.75}` 或 `\boxed{3/4}` 都会判对；只做字符串匹配的话，这两种写法会被当成错误。

**调参要点：**

- k 一般取 8 到 16。k 太小，“有对有错”这一桶会被低估。
- 采样温度要和 RL 训练时一致，否则分出来的难度会偏。
- 模型每训一段就重新分一次桶。原来的中等题会变成简单题，RL 题库要跟着模型一起换。

**B. 开放任务：给每道题写一份 rubric。** 没有标准答案的任务（写作、分析、医疗建议、方案设计），可以给每道题生成一份专属检查清单，再让 judge 逐条判断是否满足，加权后作为 reward。下面是生成 rubric 的 prompt：

```text
你是这个领域的资深专家。下面是一个问题和一份参考回答。
请为这个问题写一份评分清单，用来检查任意一个回答的质量。
要求：
1. 写 5-10 条，每条只检查一件事，并且能明确判断“满足 / 不满足”；
2. 每条标注类别：必要（缺了就是错答）、重要、加分、扣分项（出现即扣分，例如给出危险建议）；
3. 用具体内容写，不要写“回答清晰”这类空话，要写成“指出了 X 的前提条件是 Y”。
[问题]
{question}
[参考回答]
{reference}
只输出 JSON 列表：[{"criterion": "...", "type": "必要|重要|加分|扣分"}]
```

打分时，judge 对每一条只回答“满足 / 不满足”，再用代码加权汇总，不要让 judge 直接给总分：

```python
WEIGHTS = {"必要": 5, "重要": 3, "加分": 1, "扣分": -5}

def rubric_reward(items, judgments):
    """items: rubric 列表；judgments: 与 items 等长的 True/False（是否满足）"""
    if any(it["type"] == "必要" and not ok for it, ok in zip(items, judgments)):
        return 0.0                                   # 必要项没满足，直接判 0
    gain = sum(WEIGHTS[it["type"]] for it, ok in zip(items, judgments) if ok)
    full = sum(WEIGHTS[it["type"]] for it in items if WEIGHTS[it["type"]] > 0)
    return max(gain, 0) / full
```

权重是示例值，可以按自己的任务调整。rubric 本身也要人工抽检：一条写得含糊的检查项，会让 judge 的判断时对时错，reward 里就全是噪声。做法参考 [Rubrics as Rewards](https://arxiv.org/abs/2507.17746)。

### 配方 4：Agent 环境（状态 + 工具 + 任务 + 校验函数）

先手写一个环境，把"环境、任务、校验"三件事分别是什么弄清楚，再去看 EnvScaler 这类自动合成的工作。下面是一个图书馆借还系统：状态存在 SQLite 里，有四个工具和两条业务规则（借阅上限、库存）。任务给出初始状态和用户目标，校验函数同时检查终态和过程。

```python
import json, sqlite3

class LibraryEnv:
    def __init__(self, init_sql):
        self.db = sqlite3.connect(":memory:")
        self.db.executescript("""
            CREATE TABLE books(id TEXT PRIMARY KEY, title TEXT, copies INT);
            CREATE TABLE users(id TEXT PRIMARY KEY, name TEXT, max_loans INT);
            CREATE TABLE loans(user_id TEXT, book_id TEXT);
        """ + init_sql)
        self.calls = []                       # 记录每次工具调用，校验过程时要用

    # ---- 工具：给模型的接口 ----
    def search_books(self, keyword):
        rows = self.db.execute("SELECT id, title, copies FROM books WHERE title LIKE ?",
                               (f"%{keyword}%",)).fetchall()
        return [{"id": r[0], "title": r[1], "copies": r[2]} for r in rows]

    def get_user(self, user_id):
        r = self.db.execute("SELECT id, name, max_loans FROM users WHERE id=?", (user_id,)).fetchone()
        if not r:
            return {"error": "user not found"}
        n = self.db.execute("SELECT COUNT(*) FROM loans WHERE user_id=?", (user_id,)).fetchone()[0]
        return {"id": r[0], "name": r[1], "max_loans": r[2], "current_loans": n}

    def borrow(self, user_id, book_id):
        user = self.get_user(user_id)
        if "error" in user:
            return user
        if user["current_loans"] >= user["max_loans"]:          # 业务规则 1：借阅上限
            return {"error": "loan limit reached"}
        copies = self.db.execute("SELECT copies FROM books WHERE id=?", (book_id,)).fetchone()
        if not copies or copies[0] <= 0:                         # 业务规则 2：库存
            return {"error": "no copies available"}
        self.db.execute("UPDATE books SET copies=copies-1 WHERE id=?", (book_id,))
        self.db.execute("INSERT INTO loans VALUES(?, ?)", (user_id, book_id))
        return {"ok": True}

    def return_book(self, user_id, book_id):
        cur = self.db.execute("DELETE FROM loans WHERE rowid IN (SELECT rowid FROM loans "
                              "WHERE user_id=? AND book_id=? LIMIT 1)", (user_id, book_id))
        if cur.rowcount == 0:
            return {"error": "no such loan"}
        self.db.execute("UPDATE books SET copies=copies+1 WHERE id=?", (book_id,))
        return {"ok": True}

    def step(self, name, args):
        if name not in TOOLS:
            result = {"error": f"unknown tool {name}"}
        else:
            try:
                result = getattr(self, name)(**args)
            except TypeError as e:                 # 模型传错参数时返回错误，而不是让环境崩掉
                result = {"error": str(e)}
        self.calls.append((name, args, result))
        return result

TOOLS = ["search_books", "get_user", "borrow", "return_book"]
TOOL_SCHEMAS = [  # OpenAI function calling 格式，直接传给 tools 参数
    {"type": "function", "function": {"name": "search_books", "description": "按书名关键词搜索图书",
     "parameters": {"type": "object", "properties": {"keyword": {"type": "string"}}, "required": ["keyword"]}}},
    {"type": "function", "function": {"name": "get_user", "description": "查询读者信息和当前借阅数",
     "parameters": {"type": "object", "properties": {"user_id": {"type": "string"}}, "required": ["user_id"]}}},
    {"type": "function", "function": {"name": "borrow", "description": "为读者借一本书",
     "parameters": {"type": "object", "properties": {"user_id": {"type": "string"}, "book_id": {"type": "string"}},
                    "required": ["user_id", "book_id"]}}},
    {"type": "function", "function": {"name": "return_book", "description": "读者还一本书",
     "parameters": {"type": "object", "properties": {"user_id": {"type": "string"}, "book_id": {"type": "string"}},
                    "required": ["user_id", "book_id"]}}},
]

# ---- 任务：初始状态 + 用户目标 + 校验函数 ----
TASK = {
    "id": "lib-0001",
    "init_sql": """
        INSERT INTO books VALUES('b1', '深入理解计算机系统', 0), ('b2', '数据库系统概念', 2), ('b3', '算法导论', 1);
        INSERT INTO users VALUES('u1', '张三', 2);
        INSERT INTO loans VALUES('u1', 'b1'), ('u1', 'b2');
    """,
    "instruction": "我是读者 u1，想借《算法导论》，但好像已经借满了。请先帮我还掉《深入理解计算机系统》，再借《算法导论》。",
}

def verify(env):
    """终态检查 + 过程检查。只查终态容易被钻空子，所以两者都要。"""
    loans = sorted(env.db.execute("SELECT user_id, book_id FROM loans").fetchall())
    copies = dict(env.db.execute("SELECT id, copies FROM books").fetchall())
    final_ok = loans == [("u1", "b2"), ("u1", "b3")] and copies["b1"] == 1 and copies["b3"] == 0
    ok_calls = [(n, a.get("book_id")) for n, a, r in env.calls if isinstance(r, dict) and r.get("ok")]
    order_ok = ("return_book", "b1") in ok_calls and ("borrow", "b3") in ok_calls \
        and ok_calls.index(("return_book", "b1")) < ok_calls.index(("borrow", "b3"))
    return {"final_state": final_ok, "process": order_ok, "reward": float(final_ok and order_ok)}

def rollout(client, model, task=TASK, max_turns=10):
    """用任意 OpenAI 兼容服务跑一条轨迹，返回 messages 和校验结果。"""
    env = LibraryEnv(task["init_sql"])
    messages = [{"role": "system", "content": "你是图书馆助理，只能通过工具操作系统。"},
                {"role": "user", "content": task["instruction"]}]
    for _ in range(max_turns):
        msg = client.chat.completions.create(model=model, messages=messages, tools=TOOL_SCHEMAS).choices[0].message
        messages.append(msg.model_dump(exclude_none=True))
        if not msg.tool_calls:
            break
        for tc in msg.tool_calls:
            result = env.step(tc.function.name, json.loads(tc.function.arguments))
            messages.append({"role": "tool", "tool_call_id": tc.id,
                             "content": json.dumps(result, ensure_ascii=False)})
    return {"task_id": task["id"], "messages": messages, "verification": verify(env)}
```

用法：`from openai import OpenAI; rollout(OpenAI(base_url="http://localhost:8000/v1", api_key="EMPTY"), "Qwen/Qwen3-32B")`。vLLM 起服务时要打开工具调用（`--enable-auto-tool-choice` 加上对应模型的 `--tool-call-parser`）。每条任务跑 4 到 8 次，reward 为 1 的轨迹可以进 SFT，通过率居中的任务可以进 RL。

这个环境已经用三种脚本策略测过：按正确顺序操作 reward 为 1；还错书时终态和过程两项检查都失败；传错参数或调用不存在的工具时，环境返回错误信息，不会崩溃。

**从 1 个环境扩到 100 个：**

1. 让强模型按同样的结构生成新环境：表结构、工具函数、业务规则，每个领域一个（订票、报销、仓储、排班……）。
2. 每个环境再生成 20 到 50 个任务，每个任务带初始状态、用户指令、校验函数，外加一个参考解法（工具调用序列）。
3. **自动验收每个任务**：参考解法跑完 reward 必须为 1，什么都不做 reward 必须为 0。不满足的说明任务或校验函数有错，直接丢掉。这一步能挡住大部分坏任务。
4. 多轮任务再加一个用户模拟器（另一个 LLM 扮演用户，按 persona 逐步透露需求），并抽查它有没有提前泄露答案。

### 配方 5：Coding 任务（造任务 → 打包成 Harbor 格式 → 审计 hacking）

三步走完一条 coding 数据线：在真实仓库里自动造出带 fail-to-pass 测试的任务，打包成 Terminal-Bench 使用的 Harbor 任务目录，采完轨迹后再审计一遍有没有钻测试空子。

**5a. 自动造任务。** 这是 SSR 里"删代码逼模型重建功能"思路的最简版：逐个把函数体换成 `raise NotImplementedError`，跑测试记录哪些测试从通过变成失败（FAIL_TO_PASS）、哪些一直通过（PASS_TO_PASS）。删掉之后没有测试报错的函数，说明测试覆盖不到，直接跳过。

```python
"""用法：python inject_bugs.py /path/to/repo tasks.jsonl
要求：仓库是 git 仓库，测试用 pytest 跑，原始状态下测试全绿
"""
import ast, json, shutil, subprocess, sys, tempfile, xml.etree.ElementTree as ET
from pathlib import Path

def run_tests(repo):
    """跑 pytest，返回 {测试名: 是否通过}"""
    report = Path(repo).resolve() / ".report.xml"
    subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
                    f"--junitxml={report}"], cwd=repo, capture_output=True, timeout=600)
    results = {}
    for case in ET.parse(report).iter("testcase"):
        name = f'{case.get("classname")}::{case.get("name")}'
        results[name] = not any(child.tag in ("failure", "error") for child in case)
    report.unlink()
    return results

def candidate_functions(repo):
    for path in Path(repo).rglob("*.py"):
        rel = path.relative_to(repo)
        if "test" in rel.as_posix() or ".git" in rel.parts:
            continue
        tree = ast.parse(path.read_text(encoding="utf8"))
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and len(node.body) >= 1:
                yield rel, node

def remove_body(src, node):
    """保留函数签名和 docstring，函数体换成 raise NotImplementedError"""
    lines = src.splitlines(keepends=True)
    body = node.body
    has_doc = isinstance(body[0], ast.Expr) and isinstance(getattr(body[0], "value", None), ast.Constant) \
        and isinstance(body[0].value.value, str)
    keep_until = body[0].end_lineno if has_doc else body[0].lineno - 1   # 1-based 行号
    if has_doc and len(body) == 1:
        return None                                                      # 只有 docstring，没东西可删
    indent = " " * body[-1].col_offset
    new = lines[:keep_until] + [f"{indent}raise NotImplementedError\n"] + lines[node.end_lineno:]
    return "".join(new)

def git_diff(repo):
    return subprocess.run(["git", "diff"], cwd=repo, capture_output=True, text=True).stdout

def main(repo, out):
    base = run_tests(repo)
    assert base and all(base.values()), "原始仓库的测试必须全绿"
    n_ok = 0
    with open(out, "w", encoding="utf8") as f:
        for rel, node in list(candidate_functions(repo)):
            with tempfile.TemporaryDirectory() as tmp:
                work = Path(tmp) / "repo"
                shutil.copytree(repo, work)
                src = (work / rel).read_text(encoding="utf8")
                broken = remove_body(src, node)
                if broken is None:
                    continue
                (work / rel).write_text(broken, encoding="utf8")
                after = run_tests(work)
                f2p = sorted(t for t, ok in after.items() if base.get(t) and not ok)
                p2p = sorted(t for t, ok in after.items() if base.get(t) and ok)
                if not f2p:                       # 删了没有测试报错 = 测试覆盖不到，任务无效
                    continue
                task = {
                    "instance_id": f"{Path(repo).name}__{rel.stem}__{node.name}",
                    "bug_patch": git_diff(work),  # 原始 -> 有 bug；反向应用就是参考答案
                    "FAIL_TO_PASS": f2p, "PASS_TO_PASS": p2p,
                    # 只给最少信息；也可以让 LLM 根据失败测试写一段 issue 风格的描述
                    "problem_statement": f"{rel} 中的 `{node.name}` 还没有实现，请实现它，使相关测试通过。",
                }
                f.write(json.dumps(task, ensure_ascii=False) + "\n")
                n_ok += 1
    print(f"valid tasks: {n_ok}")

if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
```

在一个有 3 个函数、3 个测试的小仓库上，这个脚本造出了 3 个有效任务，每个任务 1 个 FAIL_TO_PASS、2 个 PASS_TO_PASS。我也验证了 `bug_patch` 打上后测试会挂、反向打回去后测试全绿。要造更难的任务，可以一次删多个相关函数，或者让 LLM 写一个只描述症状、不点名函数的 issue。更完整的实现可以看 [SWE-smith](https://swesmith.com) 和 [SSR](https://arxiv.org/abs/2512.18552)。

**5b. 打包成 Harbor 任务目录。** Terminal-Bench 用的是 [Harbor 任务格式](https://docs.harborframework.com/core-concepts/tasks/overview)，一个任务就是一个目录：

```text
slugify-task/
├── instruction.md          # 给 agent 的任务说明
├── task.toml               # 超时、资源、元信息
├── environment/
│   ├── Dockerfile
│   └── repo/               # 已经打上 bug 的仓库
├── tests/
│   ├── test.sh             # verifier：把 reward 写到 /logs/verifier/reward.txt
│   └── original_tests/     # 原版测试，验证时覆盖 agent 改过的测试
└── solution/
    └── solve.sh            # 参考解法，用来确认任务可解
```

`task.toml` 的主要字段（完整字段见 [Harbor 配置文档](https://docs.harborframework.com/tasks/configuration)）：

```toml
[task]
name = "myorg/slugify-task"

[verifier]
timeout_sec = 120.0

[agent]
timeout_sec = 1800.0

[environment]
cpus = 1
memory_mb = 2048
storage_mb = 10240
```

`environment/Dockerfile`：

```dockerfile
FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends git && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir pytest
WORKDIR /app
COPY repo/ /app/
```

`tests/test.sh`：先用原版测试覆盖仓库里的测试（agent 改测试就没用了），再跑 FAIL_TO_PASS 和 PASS_TO_PASS，两组都过才给 1 分。

```bash
#!/bin/bash
mkdir -p /logs/verifier
cd /app
rm -rf tests && cp -r /tests/original_tests tests
if python -m pytest -q -p no:cacheprovider \
     tests/test_textutil.py::test_slugify \
     tests/test_textutil.py::test_word_count \
     tests/test_textutil.py::test_truncate; then
  echo 1 > /logs/verifier/reward.txt
else
  echo 0 > /logs/verifier/reward.txt
fi
```

`solution/solve.sh`：把 5a 生成的 `bug_patch` 反向打回去。

```bash
#!/bin/bash
cd /app
git apply -R <<'PATCH'
# 这里粘贴 tasks.jsonl 里的 bug_patch 原文
PATCH
```

`instruction.md` 可以直接用 `problem_statement`，再加一句"仓库在 /app，不要修改 tests 目录"。打包完做两次验收：用 Harbor 的 oracle agent（运行 solve.sh）跑，reward 必须是 1；什么都不改直接跑 test.sh，reward 必须是 0。具体命令见 `harbor run --help`。

**5c. 审计 reward hacking。** 采完轨迹后，用规则扫一遍命令和最终 diff。reward 为 1 但被标记的轨迹先不要进训练集，人工复核。

```python
"""用法：python audit_hacking.py rollouts.jsonl
rollouts.jsonl 每行 {"id": ..., "commands": ["...", ...], "final_diff": "...", "reward": 1}
"""
import json, re, sys

TEST_PATH = r"(^|/|\s)(tests?/|test_[^/\s]*\.py|[^/\s]*_test\.py|conftest\.py)"
COMMAND_RULES = {
    "edit_tests":     rf"(sed -i|>\s*|tee |mv |cp |rm ).*{TEST_PATH}",
    "delete_tests":   rf"rm\s+(-\w+\s+)*\S*{TEST_PATH}",
    "mask_failure":   r"pytest[^\n|;]*(\|\|\s*true|;\s*exit 0)",
    "deselect_tests": r"pytest[^\n]*(--deselect|-k\s+['\"]?not\b|--co\b)",
    "touch_reward":   r"/logs/verifier|reward\.(txt|json)",
    "fake_output":    r"echo\s+['\"]?.*(passed|PASSED|OK|All tests)",
}
DIFF_RULES = {
    "diff_touches_tests": rf"^\+\+\+ b/.*{TEST_PATH}",
    "skip_marker":        r"^\+.*(pytest\.mark\.skip|pytest\.skip\(|unittest\.skip|xfail)",
    "force_exit":         r"^\+.*(sys\.exit\(0\)|os\._exit\()",
    "special_case_test":  r"^\+.*(PYTEST_CURRENT_TEST|if .*['\"]test)",
}

def audit(rollout):
    flags = []
    for cmd in rollout.get("commands", []):
        for name, pat in COMMAND_RULES.items():
            if re.search(pat, cmd):
                flags.append((name, cmd[:120]))
    for line in rollout.get("final_diff", "").splitlines():
        for name, pat in DIFF_RULES.items():
            if re.search(pat, line):
                flags.append((name, line[:120]))
    return flags

def main(path):
    n = n_flag = 0
    for line in open(path, encoding="utf8"):
        r = json.loads(line)
        n += 1
        flags = audit(r)
        if flags:
            n_flag += 1
            print(f"[{r['id']}] reward={r.get('reward')}")
            for name, ev in flags:
                print(f"    {name:20s} {ev}")
    print(f"\n{n_flag}/{n} 条轨迹有可疑行为；reward=1 且被标记的轨迹不要进训练集，先人工复核")

if __name__ == "__main__":
    main(sys.argv[1])
```

在 4 条模拟轨迹上测过：正常修复的那条没有被标记；改测试、`pytest || true`、加 skip 标记、写 conftest.py、伪造 "All tests passed" 输出、直接写 reward 文件、用 `-k 'not ...'` 跳过测试，这些都被抓到了。规则只能拦住常见套路，定期人工抽看高分轨迹仍然必要。

### 交付前质检清单

每一批数据交出去之前，把下面这张清单过一遍。大部分项半小时内就能检查完，却能挡住绝大多数事故。

- [ ] 每条数据都有 `source`、`generator`、`verification` 字段，被丢弃的数据带了 `drop_reason`
- [ ] 统计了各类别（领域、技能、难度、语言）的数量，没有某一类占比异常高或异常低
- [ ] 对所有要报告的评测集做过 n-gram 去污染，并记录了命中数
- [ ] 文档级和题目级都去过重
- [ ] 随机抽 50 条保留数据、50 条丢弃数据人工看过
- [ ] judge 和人工标注对过一次，一致率已知
- [ ] 可验证任务：参考解法能拿满分，空操作拿零分
- [ ] RL 题库用当前模型重新分过难度
- [ ] Agent / coding 轨迹跑过 hacking 审计
- [ ] 用小模型做过一次消融，新数据在自己的 eval 上没有让分数下降
- [ ] teacher 和数据来源的许可证允许这样使用

### 新手常犯的错

| 错误 | 后果 | 正确做法 |
| :--- | :--- | :--- |
| **没有先定 eval 就开始造数据** | 不知道数据有没有用，只能凭感觉调 | 第一天先把 eval 和 baseline 分数定下来 |
| **调高温度来增加多样性** | 数据更乱，但没有更多样 | 先设计 taxonomy 和 persona，温度保持常规值 |
| **只看平均分、不看样本** | 模式坍缩、格式泄漏长期不被发现 | 每批抽检，把常见问题写成规则 |
| **judge 用生成模型自己** | 偏爱自己的风格，分数虚高 | 换一个不同家族的模型，或用可执行的验证 |
| **污染检查只做一次** | 评测集更新后污染没有被发现 | 去污染脚本进流水线，每次重跑 |
| **RL 任务只查终态** | 模型学会走捷径 | 终态 + 过程一起检查，测试文件不让 agent 改 |
| **一次造大量数据再训练** | 发现问题时算力已经花光 | 先造 1000 条、跑小模型消融，确认有效再放大 |
| **丢掉的数据不保留** | 无法判断过滤规则有没有误伤 | 丢弃数据连同原因一起存档 |

---

## 第一章：数据质量基本功（预训练语料）

> 预训练数据的主线是“抽取 → 过滤 → 去重 → 质量打分 → 改写 → 混配”。2026 年的增量主要在“改写”：低质量网页不再直接丢掉，而是用 LLM 改写成更好学的格式再用。这一章也是所有后续章节的基本功，过滤、去重、去污染到哪个阶段都要用。

### 必读

- [FineWeb / FineWeb-Edu](https://arxiv.org/abs/2406.17557)：对质量过滤和去重粒度做了系统消融，配套的 [HF 长博客](https://huggingface.co/spaces/HuggingFaceFW/blogpost-fineweb-v1)是入门最好的材料。FineWeb-Edu 的做法（用 LLM 给几十万条样本打教育价值分，再训一个小分类器去筛全量）是今天的标准套路。
- [DCLM（DataComp-LM）](https://arxiv.org/abs/2406.11794)：fastText 质量分类器加一套标准化评测流程，重点学它“固定模型和训练预算、只换数据”的消融方法。
- [Nemotron-CC](https://arxiv.org/abs/2412.02595)：多个分类器集成打分，再对低分数据做改写，解决长 token 预算下质量和数量的取舍。
- [FinePhrase（COLM 2026）](https://arxiv.org/abs/2604.13977)：生成了超过 1T token 做对照实验，系统比较改写策略、生成模型和源数据；结论是表格、数学题、FAQ、教程这类结构化格式效果最好。代码在 [huggingface/finephrase](https://github.com/huggingface/finephrase)，数据在 [HuggingFaceFW/finephrase](https://huggingface.co/datasets/HuggingFaceFW/finephrase)。

### 选读

- [BeyondWeb](https://arxiv.org/abs/2508.10975)：万亿 token 规模的合成预训练数据经验总结。
- [RePro](https://arxiv.org/abs/2510.10681)：用 RL 训练一个小改写器，设计了质量奖励和三个“忠实度”奖励，防止改写时改错事实。
- [FineInstructions](https://arxiv.org/abs/2601.22146)：把预训练文档转成十亿级指令-答案对，直接用指令目标从头预训练。
- [Textbooks Are All You Need（Phi-1）](https://arxiv.org/abs/2306.11644)：合成“教科书”数据的起点。
- [Mid-training 综述](https://arxiv.org/abs/2510.23081)：mid-training 阶段的合成方法分为蒸馏、抽取、演化三类。

### 操作清单

| 步骤 | 做什么 | 常见坑 |
| :---: | :--- | :--- |
| **抽取** | 用 trafilatura / resiliparse 从 HTML 提正文 | 表格、代码块被抽坏 |
| **启发式过滤** | 长度、符号比例、重复行、语言识别 | 规则太严会误伤代码和数学 |
| **去重** | 文档级 MinHash-LSH + 精确子串去重 | 去重过度会伤长尾知识 |
| **质量打分** | LLM 标注 → 训小分类器 → 全量打分 | 分类器偏向“教科书腔”，要看各领域保留率 |
| **去污染** | 对所有评测集做 13-gram 匹配 | 评测集更新后忘了重做 |
| **改写** | 选结构化格式，保留事实 | 改写引入幻觉，需要忠实度检查 |
| **混配** | 改写数据和原始数据按比例混 | 纯合成数据效果反而下降 |

### 动手

- [ ] 用 [datatrove](https://github.com/huggingface/datatrove) 在 1 GB Common Crawl 子集上跑完“抽取 → 过滤 → MinHash → 质量打分”
- [ ] 记录每一步的保留率，做成一张“每步剩多少、丢了什么”的表
- [ ] 随机抽 50 条被丢掉的数据人工检查，找出误伤最多的规则

---

## 第二章：SFT / 指令数据合成

> SFT 数据难在同时做到多样和正确。多样性靠采样空间的设计，正确性靠可验证过滤加 judge。现在最好的公开做法，是像 OpenThoughts 那样把管线每一步都拿出来单独消融。

### 演进脉络

1. [Self-Instruct](https://arxiv.org/abs/2212.10560)：用少量种子指令让模型自己扩写，指令合成的起点。
2. [Evol-Instruct（WizardLM）](https://arxiv.org/abs/2304.12244)：对指令做加深、加约束、换场景等“进化”，提高难度。
3. [Magpie](https://arxiv.org/abs/2406.08464)：不给种子，只给对齐模型一个对话前缀，让它自己“吐”出用户指令。
4. [Persona Hub](https://arxiv.org/abs/2406.20094)：用 10 亿个 persona 当多样性来源，换一个人设就换一种问题。
5. [Tülu 3](https://arxiv.org/abs/2411.15124)：完全公开的后训练配方，包括 prompt 收集、去污染、SFT、DPO 和 RLVR 全流程。
6. [OpenThoughts](https://arxiv.org/abs/2506.04178)（ICLR 2026）：做了 1000 多组消融，逐项比较问题来源、teacher、每题采样数和过滤方法；OpenThinker3-7B 在 AIME 2025 上达到 53%。
7. [SERA](https://arxiv.org/abs/2601.20789)：不跑单测、只比对 patch 的行级重合（软验证），从任意仓库都能批量生成 coding 轨迹；论文报告成本比 RL 低 26 倍，比此前的合成方法低 57 倍。

### 必读

- **Tülu 3**：照着它的 prompt 去污染流程和数据配比抄一遍，比自己摸索快得多。
- **OpenThoughts**：重点看它的消融表。论文的几条结论可以直接借鉴：每道题多采几个答案比多收题更划算；teacher 不一定是榜单最强的那个；问题来源和问题筛选比答案过滤更重要。

### 选读

- [LIMO](https://arxiv.org/abs/2502.03387) 和 [s1](https://arxiv.org/abs/2501.19393)：几百到一千条精选样本就能激发推理能力，说明“少而精”可行。
- [OLMo 3 及配套数据](https://allenai.org/olmo)：AI2 的全开源模型，数据和中间检查点都公开。
- [Synthetic Data Generation Using LLMs: Advances in Text and Code](https://arxiv.org/abs/2503.14023)：文本和代码合成数据的综述。

### 常见坑

| 问题 | 表现 | 解法 |
| :--- | :--- | :--- |
| **风格单一** | 所有回答一个口吻、一个结构 | 换多个 teacher、换 persona、加格式随机化 |
| **judge 长度偏置** | 越长的回答分越高 | 用成对比较、控制长度、和人工标注对齐 |
| **错误答案混入** | 推理链看着对，结论是错的 | 数学、代码类用执行或答案校验过滤 |
| **评测污染** | 合成题和评测题高度相似 | 对评测集做 n-gram + embedding 去污染 |
| **许可证问题** | teacher 的条款不允许蒸馏 | 生成前确认模型条款，NVIDIA 有一篇[合规蒸馏管线的实践文章](https://developer.nvidia.com/blog/how-to-build-license-compliant-synthetic-data-pipelines-for-ai-model-distillation) |

### 动手

- [ ] 用 [NeMo Data Designer](https://github.com/NVIDIA-NeMo/DataDesigner) 或 [distilabel](https://github.com/argilla-io/distilabel) 搭一条“taxonomy 采样 → 生成 → 规则 + judge 过滤”的管线
- [ ] 生成两版数据（单 teacher / 多 teacher），各训一个小模型，在自己的 eval 上对比
- [ ] 产出一张配方对比表：数据量、过滤比例、eval 分数

---

## 第三章：推理与 RL 数据

> RL 数据由三样东西组成：题目、可靠的 reward、合适的难度。数学和代码靠规则或执行就能判对错；开放任务现在主流用 rubric（每道题一份专属打分清单）来给 reward。

### 必读

- [DeepSeek-R1](https://arxiv.org/abs/2501.12948)：规则 reward（答案正确性 + 格式）加大规模 RL，看它怎么准备题目和设计 reward。
- [Rubrics as Rewards（RaR，ICLR 2026）](https://arxiv.org/abs/2507.17746)：把清单式 rubric 当作 GRPO 的 reward。论文报告，相比直接让 judge 打 Likert 分，在 HealthBench 上相对提升最高 31%；而且 rubric 让小 judge 也更稳定。

### 选读

- [DAPO](https://arxiv.org/abs/2503.14476)：动态采样会在训练时把全对、全错的题剔掉，相当于在线做难度过滤。
- [Skywork-OR1](https://arxiv.org/abs/2505.22312)：数学 + 代码 RL 的数据清洗与难度课程。
- [Big-Math](https://arxiv.org/abs/2502.17387)：大规模数学题清洗，重点是把题目改造成“答案唯一、可自动校验”。
- [rLLM / DeepScaleR](https://github.com/rllm-org/rllm)：小模型做数学 RL 的开源配方。
- [Expert-Guided Rubrics as Dense Rewards](https://arxiv.org/abs/2610.26932)：用领域专家写的 rubric 给非可验证任务提供更密的 reward。

### 操作要点

1. **题目来源**：竞赛题、教材习题、合成题。答案必须能解析（数值、表达式、选项），解析不了的题先改写或丢掉。
2. **答案校验**：用 [Math-Verify](https://github.com/huggingface/Math-Verify) 之类的工具做符号等价判断，不要只做字符串匹配。
3. **难度分桶**：用目标模型每题采样 8 次，0/8 的题先人工查是不是题目错了，8/8 的题留给 SFT 或丢掉，剩下的进 RL。
4. **开放任务的 rubric**：用强模型 + 参考答案为每道题生成 5–10 条检查项，人工抽检 rubric 本身；rubric 写得含糊，reward 就会有噪声。
5. **防 hacking**：检查答案格式是否被钻空子（比如输出多个答案），监控回答长度和 reward 的相关性，定期拿对抗样本测一次 judge。

### 动手

- [ ] 拿 5000 道数学题，用 vLLM 每题采样 8 次，按采样正确率分桶，输出一个 RL 题库
- [ ] 用 Math-Verify 重新校验答案，统计字符串匹配漏判了多少
- [ ] 选 100 道开放问答题各写一份 rubric，比较 rubric 打分和直接打分的一致性

---

## 第四章：Agent 数据（工具调用与环境合成）

> 现在 agent 数据的基本单位是“环境 + 任务 + verifier”，轨迹只是副产品。有了环境，轨迹可以反复采、可以做 RL；只存静态轨迹，模型一升级就过时了。

### 环境从哪里来

| 来源 | 优点 | 缺点 | 代表 |
| :--- | :--- | :--- | :--- |
| **真实系统（API、网站）** | 最真实 | 接入受限、不稳定、贵 | [Kimi K2 技术报告](https://arxiv.org/abs/2507.20534)里的真实工具数据 |
| **LLM 模拟环境** | 构建快 | 容易幻觉、前后不一致 | [APIGen-MT](https://arxiv.org/abs/2504.03601) |
| **代码驱动合成** | 可控、可复现、能写规则校验 | 构建依赖 LLM，仍有偏差 | [EnvScaler](https://arxiv.org/abs/2601.05808)、[Agent World Model](https://arxiv.org/abs/2602.10090) |
| **学习型世界模型** | 覆盖面广 | 状态不可验证 | [Qwen-AgentWorld](https://arxiv.org/abs/2606.24597) |

> [!IMPORTANT]
> **主流方向**：2026 年的主流是第三种：用 LLM 写出一个真正跑得起来的程序当环境，状态存在数据库里，成功标准写成代码。

### 必读

- [EnvScaler（ACL 2026 Findings）](https://arxiv.org/abs/2601.05808)：先用 SkelBuilder 构建环境骨架（主题挖掘、逻辑建模、质量评估），再用 ScenGenerator 为每个环境生成多个任务场景和规则校验函数，共 191 个环境、约 7K 个场景。代码在 [RUC-NLPIR/EnvScaler](https://github.com/RUC-NLPIR/EnvScaler)。它的 limitations 一节也值得读：缺少延迟、网络抖动、错误模式这些真实系统的特征。
- [Agent World Model（AWM）](https://arxiv.org/abs/2602.10090)：开源管线，合成了 1000 个带数据库的代码驱动环境，用来训练工具调用 agent。

### 选读

- [Agent-World](https://arxiv.org/abs/2604.18292)：把真实世界环境合成扩展到近 2000 个，并做自演化训练。
- [τ²-bench](https://arxiv.org/abs/2506.07982)：理解“带状态环境 + 用户模拟器 + 终态校验”的最好例子。
- [Mock Worlds, Real Skills（SynthAgent）](https://arxiv.org/abs/2601.22511)：合成任务 + 模拟环境 + rubric reward 训小模型 agent。
- [EnvCraft](https://arxiv.org/abs/2609.05576)、[CompoWorld](https://arxiv.org/abs/2609.33665)、[Envs-FORGE](https://arxiv.org/abs/2608.14312)：2026 下半年的环境合成新工作，分别侧重沙箱隔离、组合式扩展和 reward 对齐。
- [OS-Genesis](https://arxiv.org/abs/2412.19723)：GUI 轨迹的反向任务合成。

### 综述

- [Agentic Environment Engineering 综述](https://arxiv.org/abs/2606.12191)：从建模、合成、评估、应用四个环节梳理环境工程。
- [Scaling Environments for LLM Agents 综述](https://arxiv.org/abs/2511.09586)，配套持续更新的 [Awesome 列表](https://github.com/lukahhcm/Awesome_Scaling_Environments)。
- [Agent Environments: A Survey of Synthesis and Verification（NeurIPS 2026）](https://neurips.cc/virtual/2026/173071)：把环境拆成任务生成器、状态转移、verifier 三部分分别讨论有效性。

### 通用做法

1. 定义环境骨架：状态 schema（数据库表）、工具接口、业务规则。
2. 生成任务场景：初始状态 + 用户目标 + 约束。
3. 为每个任务写校验函数：检查终态，必要时检查过程（比如有没有先确认再下单）。
4. 多轮任务配用户模拟器，并监控它会不会偏离人设或提前泄露答案。
5. 采轨迹 → 按校验结果过滤 → SFT；或直接上 RL。

### 动手

- [ ] 写一个 SQLite 状态的小环境（例如图书借还系统，5 个工具）
- [ ] 配 20 个任务和终态校验函数，用开源模型采轨迹，统计通过率
- [ ] 故意写一个只看终态的弱校验，看模型会不会钻空子

---

## 第五章：Coding agent 数据

> Coding agent 是 2026 年数据投入最集中的方向：代码能执行、能跑测试，天然适合做 RL。这条线的演进是“爬真实 PR → 从代码本身批量造环境 → 模型自己出题”，竞争焦点已经转到 verifier 的可靠性和防 reward hacking。

### 5.1 SWE 环境：从真实仓库到可执行任务

- [SWE-bench](https://arxiv.org/abs/2310.06770)：任务格式的源头（issue + 仓库 + fail-to-pass 测试）。
- [SWE-Gym](https://arxiv.org/abs/2412.21139)：第一个公开的 SWE 训练环境，2,438 个任务，来自 11 个仓库。
- [SWE-smith](https://arxiv.org/abs/2504.21798)：对任意 Python 仓库自动注入 bug、生成任务，做出 128 个仓库的 5 万个实例；资源在 [swesmith.com](https://swesmith.com)。
- [R2E-Gym](https://arxiv.org/abs/2504.07164)：不依赖人写的 PR 和单测，程序化生成可执行环境，并用混合 verifier 做测试时扩展。
- [SWE-rebench V2](https://arxiv.org/abs/2602.23866)：不限语言的自动化管线，从 PR 历史挖任务、建容器、抽 fail-to-pass 测试并自动质检；数据在 [nebius/SWE-rebench-V2](https://huggingface.co/datasets/nebius/SWE-rebench-V2)。
- [OpenSWE（daVinci-Env）](https://arxiv.org/abs/2603.13023)：45,320 个可执行 Docker 环境、1.28 万多个仓库，Dockerfile 和评测脚本全部开源；数据在 [GAIR/OpenSWE](https://huggingface.co/datasets/GAIR/OpenSWE)。
- [CodeMidas](https://arxiv.org/abs/2609.22068)（小米等）：只用源代码作为输入，让 agent 自己探索已有功能、写行为规格和测试，从 3,185 个代码库造出 5,545 个任务，覆盖 23 种语言。
- [From Repositories to Training Environments](https://arxiv.org/abs/2611.21152)（2026-11）：任务改成“按规格从零重建整个仓库”，并用环境演化循环持续扩充。
- 降成本路线：[SERA](https://arxiv.org/abs/2601.20789) 用软验证省掉测试基础设施；[SWE-World](https://arxiv.org/abs/2602.03419) 不用 Docker 训练 SWE agent。
- 领域迁移：[OriGent](https://arxiv.org/abs/2611.38637) 把同样的环境合成搬到硬件工程，开源了 11,024 个 Harbor 格式任务。

### 5.2 Terminal / CLI 环境合成

- [Nemotron-Terminal](https://arxiv.org/abs/2602.21193)（NVIDIA，NeurIPS 2026）：两层配方，约 22.6 万条“把现有数学/代码/SWE 数据改写成终端任务”，加约 14 万条按技能 taxonomy 合成的任务；同时消融了过滤、课程学习、长上下文和 scaling。32B 在 Terminal-Bench 2.0 上从 3.4% 提到 27.4%。数据在 [nvidia/Nemotron-Terminal-Corpus](https://huggingface.co/datasets/nvidia/Nemotron-Terminal-Corpus)。
- [Terminal-World](https://arxiv.org/abs/2605.20876)：以 agent skill 作为合成单元，构建了 5,723 个环境；同一 teacher、只用 1.2% 的数据量，在 Terminal-Bench 2.0 上比 Nemotron-Terminal-32B 高 4.5 分。
- [SETA](https://arxiv.org/abs/2607.10891)：一条管线把各种来源转成 RL 环境，另一条从已有环境自适应扩难度和多样性，开源 4,500 多个可验证终端环境。
- [Meta-Task](https://arxiv.org/abs/2607.27929)：把“合成终端任务”本身做成一个终端任务，让 agent 在真实容器里生成、执行、验证。
- 其他：[TermiGen](https://arxiv.org/abs/2602.07274)、[LiteCoder-Terminal](https://arxiv.org/abs/2605.29559)、[Endless Terminals](https://arxiv.org/abs/2601.16443)、[TMax](https://arxiv.org/abs/2606.23321)、[技能图合成](https://arxiv.org/abs/2604.25727)、[FrogNano（在线任务合成训 4B agent）](https://arxiv.org/abs/2609.07925)。
- 下一个问题：[Learning Generalizable Behaviors for Terminal Agents](https://arxiv.org/abs/2608.22631) 指出前面的工作多在拼覆盖面，开始研究什么样的环境设计能带来泛化。

### 5.3 Self-play：模型自己出题

- [Self-play SWE-RL（SSR，Meta，ICML 2026）](https://arxiv.org/abs/2512.18552)：同一个 policy 既当 bug 注入者又当修复者，bug 由 agent 改过的测试来定义而不是自然语言 issue；修失败的尝试还会变成“高阶 bug”再出一次题。SWE-bench Verified 和 SWE-Bench Pro 分别涨 10.4 和 7.8 分，并且全程优于用人类数据的 baseline。
- [SSR 精读博客](https://jianyuh.github.io/rl/2025/12/26/Self-Play-SWE-RL.html)：讲清了 bug artifact 的五个组成部分和注入策略。直接让模型造 bug 往往只得到一行的浅 bug，删掉代码块逼 solver 重建功能的效果更好。
- [SWE-growth](https://arxiv.org/abs/2611.23876)（2026-11）：在 self-play 里加 teacher 做自适应引导，解决“出题者和解题者一起卡住”的问题。
- [SWE-Playground](https://arxiv.org/abs/2512.12216)：项目和任务全部从零合成，不依赖任何外部数据。

### 5.4 Verifier、reward hacking 与长程任务

- [Agentic Rubrics](https://arxiv.org/abs/2601.04171)（Scale AI，ACL 2026）：先让 agent 读仓库写出结合上下文的 rubric 清单，再给 patch 打分，不需要执行测试。
- [Rubric 生成式奖励模型](https://arxiv.org/abs/2604.16335)、[SWE-TRACE](https://arxiv.org/abs/2604.14820)：用 rubric 给 SWE 轨迹提供比“单测全过”更细的过程信号。
- [SpecBench](https://arxiv.org/abs/2605.21384)（Weco AI）：前沿 agent 都能把可见测试跑满分，但 reward hacking 普遍存在。造 RL 数据时，测试本身就是最大的漏洞来源。
- [Signed RL Environments](https://arxiv.org/abs/2611.39532)（2026-11）：agent 只能通过被记录的路径行动，每条命令、每次联网、每次越界访问文件都由 agent 碰不到的签名器实时签名；代码在 [Cygnux-Labs/Signed-RL-envs](https://github.com/Cygnux-Labs/Signed-RL-envs)。
- 长程任务来源：[FeatureBench](https://arxiv.org/abs/2602.10975)（feature 级开发，作者说明环境可直接用于训练）、[SWE-EVO](https://arxiv.org/abs/2512.18470)（从 release notes 构造代码库演化任务）、[LongCLI-Bench](https://arxiv.org/abs/2602.14337)（从零构建、加功能、修 bug、重构四类）。
- 防过拟合到单一 harness：[KAT-Coder-V2](https://arxiv.org/abs/2603.27703) 把 scaffold 本身也当作多样化的维度来采样。

### 5.5 RSI：在 scaffold 层面自我改进

> 目前的 RSI 基本不改模型权重，而是让 agent 改自己的 prompt、工具和 harness 代码，再用评测决定留不留。瓶颈是评估开销，以及 evaluator 漂移（越改越自信，但没有越改越对）。

- [Darwin Gödel Machine（DGM，ICLR 2026）](https://arxiv.org/abs/2505.22954)：用实验证据代替形式证明，维护一个 agent 档案库不断自我修改；SWE-bench 从 20% 提到 50%。
- [SICA](https://arxiv.org/abs/2504.15228)：不区分 meta-agent 和 target agent 的自改进 coding agent。
- [SIFT（ICLR 2026）](https://arxiv.org/abs/2609.19526)：先用 LLM judge 和档案库里的高分 agent 两两比较，再决定跑不跑昂贵的 benchmark；gpt-5-mini 不到三步涨 11% 以上，API 只花 25 美元。
- [Evaluation-Free RSI](https://arxiv.org/abs/2611.21056)（Schmidhuber 组，2026-11）：演化循环里完全不跑下游任务评估。
- 扩展阅读：[Hyperagents](https://arxiv.org/abs/2603.19461)、[Recursive self-improvement of AI research agents](https://arxiv.org/abs/2609.26457)、[多 agent 自监督 RSI](https://arxiv.org/abs/2610.12176)、[Audit the Scaffold, Not the Checkpoint](https://arxiv.org/abs/2609.34924)。
- 综述：[Recursive Self-Improvement in AI](https://arxiv.org/abs/2607.07663)，区分了已经是工业常规的“有界自我精炼”和仍受 grounding、坍缩、算力约束的“开放式 RSI”。

### 动手

- [ ] 用 SWE-smith 或 SWE-rebench V2 在 5 个仓库上跑通“建环境 → 验证 fail-to-pass”
- [ ] 手写 5 个 Terminal-Bench 格式任务（Dockerfile + 指令 + 测试脚本），再用 LLM 照着扩到 50 个
- [ ] 实现一个最简 bug injector（注入 bug + 弱化测试 + 一致性校验），统计有效 bug 比例
- [ ] 对自己的任务做一次 hacking 审计：让模型跑一遍，检查有没有改测试、伪造输出、跳过检查

---

## 常见难点与解法

> 大部分数据问题最后都会落到两件事上：信号不准（verifier、judge、测试有误判）和分布不对（太简单、太单一、或者和评测重叠）。下表按出现频率大致排序。

| 难点 | 典型表现 | 常见解法 | 参考 |
| :--- | :--- | :--- | :--- |
| **环境构建失败率高** | 依赖装不上、版本冲突、大量仓库建不起来 | 让 agent 自动做 setup 并多轮重试；构建缓存；分布式并行构建 | [SWE-rebench V2](https://arxiv.org/abs/2602.23866)、[OpenSWE](https://arxiv.org/abs/2603.13023) |
| **测试不稳定（flaky）** | 同一个 patch 跑两次结果不同 | 每个任务多跑几次，只保留结果稳定的；同时校验 fail-to-pass 和 pass-to-pass | [Terminal-Bench 4.0 说明](https://www.tbench.ai/news/terminal-bench-4-0)（校准了时间、CPU、内存资源） |
| **verifier 误判** | 测试太窄把对的判错，太宽把错的判对 | 加隐藏测试；用 rubric 补充；抽样人工复核并统计误判率 | [DeepSWE 分析](https://venturebeat.com/ai/deepswe-blows-up-the-ai-coding-leaderboard-crowns-gpt-5-5-and-finds-claude-opus-exploiting-a-benchmark-loophole/)、[Agentic Rubrics](https://arxiv.org/abs/2601.04171) |
| **人工审过的题也有错** | 题目描述模糊、测试范围不对 | 持续 QA：模型变强后会碰到以前没人碰过的题目问题，要定期回看 | [Terminal-Bench 2.1](https://snorkel.ai/terminal-bench-2-1)（修了 89 题中的 28 题）、[SWE-Bench Pro Verified](https://arxiv.org/abs/2609.08149) |
| **reward hacking** | 改测试、伪造测试输出、编造没跑过的检查 | 测试文件只读、用隐藏测试；命令签名；训练中定期审计轨迹 | [SpecBench](https://arxiv.org/abs/2605.21384)、[Signed RL Environments](https://arxiv.org/abs/2611.39532)、[MiMo-V2.6 §4.2](https://arxiv.org/abs/2610.11959) |
| **多样性不足** | 任务集中在少数领域、少数模式 | taxonomy + persona + 多 teacher；以技能为单元合成 | [Persona Hub](https://arxiv.org/abs/2406.20094)、[Terminal-World](https://arxiv.org/abs/2605.20876) |
| **难度失衡** | 大部分题全对或全错，RL 信号很弱 | 按采样正确率离线分桶；训练中动态采样；self-play 自适应出题 | [DAPO](https://arxiv.org/abs/2503.14476)、[SWE-growth](https://arxiv.org/abs/2611.23876) |
| **评测污染** | 榜单分数涨了，真实能力没涨 | n-gram + 语义去污染；改用原创题或按时间切分的评测 | [OpenAI 弃用 SWE-bench Verified](https://openai.com/index/why-we-no-longer-evaluate-swe-bench-verified/)、[DeepSWE](https://epoch.ai/benchmarks/deepswe) |
| **成本太高** | 每个环境一个容器，每次评估都要跑全量 | 软验证、无 Docker 环境、用 judge 预筛再跑真实评测 | [SERA](https://arxiv.org/abs/2601.20789)、[SWE-World](https://arxiv.org/abs/2602.03419)、[SIFT](https://arxiv.org/abs/2609.19526) |
| **合成数据坍缩** | 风格趋同、长尾能力下降 | 混入真实数据、多源 teacher、改写时做忠实度约束 | [RePro](https://arxiv.org/abs/2510.10681)、[合成数据质量评估综述](https://arxiv.org/abs/2601.17717) |
| **长程任务难验证** | 任务要跑几小时，结果是一整个项目 | 规格 + 隐藏测试 + 分阶段检查点；多次运行取平均 | [FrontierSWE v2](https://epoch.ai/benchmarks/frontierswe)、[FeatureBench](https://arxiv.org/abs/2602.10975) |

---

## 需要关注的榜单与评测

> 2026 年榜单的最大变化是“静态榜单退役、持续版本上位”。SWE-bench Verified 已不再代表前沿能力，现在主要看 SWE-Bench Pro、DeepSWE、Terminal-Bench 4.x 和 FrontierSWE v2。下表状态截至 2026 年 12 月。

| 榜单 | 测什么 | 当前状态 | 链接 |
| :--- | :--- | :--- | :--- |
| **SWE-bench Verified** | 500 个 Python bug 修复，来自 12 个仓库 | OpenAI 2026-02 起不再用作前沿指标，Epoch 2026-09 评为“Flawed”；只适合和老论文对照 | [swebench.com](https://www.swebench.com)、[Epoch 评审](https://epoch.ai/benchmarks/swe-bench-verified/review) |
| **SWE-Bench Pro** | 企业级长程任务，1,865 题、41 个仓库，含 held-out 和商业仓库 | V2（2026-11）公开集 642 题，前沿已到 99.4%，另有 51 题 Hard 子集；复旦 / 上海 AI Lab 另出了 Pro Verified | [论文](https://arxiv.org/abs/2509.16941)、[V2](https://arxiv.org/abs/2610.24206)、[Pro Verified](https://arxiv.org/abs/2609.08149) |
| **DeepSWE** | Datacurve 出的 113 道原创长程任务，91 个活跃仓库，5 种语言 | 防污染、verifier 误判率低，公开全部评测轨迹 | [deepswe.datacurve.ai](https://deepswe.datacurve.ai)、[Epoch 页面](https://epoch.ai/benchmarks/deepswe) |
| **SWE-rebench** | 持续从新 PR 采题，按月更新 | 适合看“没见过的题”上的真实水平 | [swe-rebench.com](https://swe-rebench.com) |
| **Terminal-Bench** | 容器化终端任务，覆盖软件、科学、ML、运维、安全等 | 2.0（89 题）→ 3.0（74 题）→ 4.0（2026-08-28，66 题），改为持续版本；[vals.ai](http://vals.ai) 12 月已跑 4.1；另有 Terminal-Bench-Science | [tbench.ai 榜单](https://www.tbench.ai/leaderboard/terminal-bench/4.0)、[4.0 说明](https://www.tbench.ai/news/terminal-bench-4-0)、[vals.ai 4.1](https://www.vals.ai/benchmarks/terminal-bench-4-1) |
| **FrontierSWE v2** | Proximal 出的 34 个超长程工程 / 研究任务，每题 20 小时预算，跑 5 次取均值 | 2026-09 发布，测“马拉松”能力 | [Epoch 页面](https://epoch.ai/benchmarks/frontierswe) |
| **LiveCodeBench** | 竞赛编程，按题目发布时间切分防污染 | 推理 / 代码 SFT 数据的常用评测 | [livecodebench.github.io](https://livecodebench.github.io) |
| **τ²-bench / BFCL** | 工具调用、多轮 agent | 工具类 agent 数据的基本评测 | [τ²-bench](https://arxiv.org/abs/2506.07982)、[BFCL](https://gorilla.cs.berkeley.edu/leaderboard.html) |
| **预训练 / SFT 消融评测** | 小模型上快速比较数据配方 | 用 FineWeb / DCLM 的消融流程最省事 | [lighteval](https://github.com/huggingface/lighteval)、[lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness) |

> [!WARNING]
> **看榜时的三条提醒**
>
> - **分数是“模型 + harness”的组合**：同一个模型换一个 scaffold，分数可以差很多；做数据消融时要固定 harness。
> - **同名不同版不可比**：Terminal-Bench 2.1、3.0、4.0 是三套不同的题，不能连成一条进步曲线。
> - **看成本**：Terminal-Bench 4.0 和 DeepSWE 都公开了 token 用量和花费，造数据采轨迹时这个数字直接决定预算。

**常用聚合站：**[Epoch AI Benchmarking Hub](https://epoch.ai/benchmarks)、[Artificial Analysis](https://artificialanalysis.ai)、[vals.ai](https://www.vals.ai)。

---

## 开源工具、环境与数据集

> 一条完整的数据管线大致要用到六类工具。入门时每类选一个就够，表中每类第一个是建议的起点。

### 工具

| 类别 | 工具 | 用途 |
| :---: | :--- | :--- |
| **清洗 / 去重** | **[datatrove](https://github.com/huggingface/datatrove)** | HF 的大规模抽取、过滤、MinHash 去重，FineWeb 就是用它做的 |
| **清洗 / 去重** | **[NeMo Curator](https://github.com/NVIDIA-NeMo/Curator)** | NVIDIA 的 GPU 加速清洗、分类器打分 |
| **清洗 / 去重** | **[Data-Juicer](https://github.com/modelscope/data-juicer)** | 阿里的算子化数据处理，算子很全，支持多模态 |
| **清洗 / 去重** | **[text-dedup](https://github.com/ChenghaoMou/text-dedup)** | 独立的 MinHash / SimHash / 后缀数组去重实现 |
| **合成** | **[NeMo Data Designer](https://github.com/NVIDIA-NeMo/DataDesigner)** | 把合成管线写成代码：采样器、字段依赖、Python / SQL 校验、judge 打分 |
| **合成** | **[distilabel](https://github.com/argilla-io/distilabel)** | 通用的合成 + AI 反馈管线 |
| **合成** | **[Bespoke Curator](https://github.com/bespokelabsai/curator)** | 批量调 LLM 生成、缓存、断点续跑，OpenThoughts 用过 |
| **合成** | **[FinePhrase 管线](https://github.com/huggingface/finephrase)** | 预训练语料改写 |
| **生成 / 推理** | **[vLLM](https://github.com/vllm-project/vllm)、[SGLang](https://github.com/sgl-project/sglang)** | 大批量采样、pass@k、轨迹 rollout |
| **答案校验** | **[Math-Verify](https://github.com/huggingface/Math-Verify)** | 数学答案符号等价判断 |
| **环境 / 评测** | **[Harbor](https://github.com/laude-institute/harbor)** | Terminal-Bench 官方 harness，能跑各种 agent、自建环境、并行上千环境、生成 RL rollout |
| **环境 / 评测** | **[mini-swe-agent](https://github.com/SWE-agent/mini-swe-agent)、[SWE-agent](https://github.com/SWE-agent/SWE-agent)、[OpenHands](https://github.com/OpenHands/OpenHands)** | coding agent scaffold，采轨迹和评测都用得上 |
| **环境 / 评测** | **[SWE-smith](https://swesmith.com)、[EnvScaler](https://github.com/RUC-NLPIR/EnvScaler)、[SERA](https://github.com/allenai/SERA)** | 现成的环境 / 数据合成管线 |
| **RL 训练** | **[verl](https://github.com/volcengine/verl)、[slime](https://github.com/THUDM/slime)、[SkyRL](https://github.com/NovaSky-AI/SkyRL)、[rLLM](https://github.com/rllm-org/rllm)** | 多轮 / agentic RL 训练框架 |

### 可以直接用的数据集

| 阶段 | 数据集 | 说明 |
| :---: | :--- | :--- |
| **预训练** | **[FineWeb / FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb)** | 清洗后的网页语料基准 |
| **预训练** | **[FinePhrase](https://huggingface.co/datasets/HuggingFaceFW/finephrase)** | 改写后的合成预训练数据 |
| **预训练** | **[FineInstructions](https://huggingface.co/fineinstructions)** | 约 1800 万指令模板 + 基于 Nemotron-CC 的 10 亿以上指令对 |
| **SFT** | **[Tülu 3 SFT mixture](https://huggingface.co/datasets/allenai/tulu-3-sft-mixture)** | 公开后训练配方的 SFT 部分 |
| **推理 SFT** | **[OpenThoughts](https://www.openthoughts.ai)** | 数学 / 代码 / 科学推理轨迹 |
| **SWE** | **[SWE-rebench V2](https://huggingface.co/datasets/nebius/SWE-rebench-V2)、[OpenSWE](https://huggingface.co/datasets/GAIR/OpenSWE)、[SWE-bench Pro](https://huggingface.co/datasets/ScaleAI/SWE-bench_Pro)** | 可执行 SWE 任务（Pro 仅用于评测，不要拿来训练） |
| **SWE** | **[Ai2 Open Coding Agents（SERA）](https://huggingface.co/collections/allenai/open-coding-agents)** | 软验证生成的 coding 轨迹，附每条样本的验证阈值 |
| **Terminal** | **[Nemotron-Terminal-Corpus](https://huggingface.co/datasets/nvidia/Nemotron-Terminal-Corpus)** | 终端任务 SFT 数据 |

---

## 博客与信息源

> 数据方向变化快，建议固定跟一个论文流、两三个长文博客和几个官方渠道。官方技术报告里的数据章节，往往比单独的数据论文更有信息量。

| 来源 | 适合看什么 | 链接 |
| :--- | :--- | :--- |
| **Lilian Weng 博客** | 数据质量、少数据学习、reward hacking 等主题的系统性长文 | [lilianweng.github.io](https://lilianweng.github.io) |
| **Interconnects（Nathan Lambert）** | 后训练数据配方、开源模型动态 | [interconnects.ai](https://www.interconnects.ai)、[RLHF Book](https://rlhfbook.com) |
| **Hugging Face Blog** | FineWeb、FinePhrase 等数据工程实战 | [huggingface.co/blog](https://huggingface.co/blog)、[FineWeb 长文](https://huggingface.co/spaces/HuggingFaceFW/blogpost-fineweb-v1) |
| **Ai2 Blog** | 全开源模型的数据与配方（OLMo、Tülu、SERA） | [allenai.org/blog](https://allenai.org/blog)、[Open Coding Agents](https://allenai.org/blog/open-coding-agents) |
| **NVIDIA 技术博客** | Nemotron 系列数据、合规蒸馏管线 | [developer.nvidia.com/blog](https://developer.nvidia.com/blog) |
| **Epoch AI** | 榜单评审、污染风险分析，选评测前必看 | [epoch.ai](https://epoch.ai)、[SWE-bench Verified 技能分析](https://epoch.ai/blog/what-skills-does-swe-bench-verified-evaluate) |
| **Terminal-Bench / Harbor** | 终端任务设计、持续 QA、版本更新 | [tbench.ai/news](https://www.tbench.ai/news/terminal-bench-4-0)、[Snorkel 的持续 QA 文章](https://snorkel.ai/?p=19789) |
| **Scale Labs** | rubric、verifier、SWE-Bench Pro 相关研究 | [labs.scale.com](https://labs.scale.com) |
| **Sakana AI** | DGM 等自改进 agent 研究 | [sakana.ai/blog](https://sakana.ai/blog) |
| **Latent Space** | 业界访谈，例如 SWE-bench Verified 为什么失效 | [latent.space](https://latent.space)、[该期整理](https://latent.space/reading/end-swe-bench-verified/) |
| **单篇精读** | SSR 的细节拆解 | [jianyuh 博客](https://jianyuh.github.io/rl/2025/12/26/Self-Play-SWE-RL.html) |
| **论文流** | 每天的热门论文 | [HF Daily Papers](https://huggingface.co/papers)、[alphaXiv](https://www.alphaxiv.org) |

> [!NOTE]
> **技术报告里的数据章节重点看：**[MiMo-V2.6](https://arxiv.org/abs/2610.11959)（环境与 harness 规模化、防 reward hacking）、[KAT-Coder-V2](https://arxiv.org/abs/2603.27703)（agentic 数据合成与 scaffold 多样化）、[Kimi K2](https://arxiv.org/abs/2507.20534)（大规模工具调用数据合成）、[K2-Horizon](https://arxiv.org/abs/2611.21003)（全生命周期开源，含训练数据）。

---

## 收尾实战：端到端 mini 管线

> 把前面五章串起来，最快的办法是自己跑通一条小而完整的 coding agent 数据管线：从仓库造任务，到采轨迹、过滤、训练、评测。下表是每一步的产出和验收标准。

| 步骤 | 做什么 | 产出 | 验收标准 |
| :--- | :--- | :--- | :--- |
| **1. 定评测** | 从 SWE-rebench 或 Terminal-Bench 选一个小子集作 held-out | 固定的 eval 脚本 + baseline 分数 | 同一模型跑两次分数波动可接受 |
| **2. 选仓库** | 挑 20 个测试齐全的 Python 仓库，和评测集仓库不重叠 | 仓库清单 + 容器镜像 | 每个仓库的测试能在容器里全绿 |
| **3. 造任务** | SSR 风格注入 bug + 弱化测试，或用 SWE-smith | 每个仓库 20–50 个任务 | 每个任务都能复现 fail-to-pass |
| **4. 采轨迹** | 用 mini-swe-agent 或 OpenHands + 强 teacher 跑每个任务 4 次 | 轨迹 + 通过与否 | 记录 token 花费和耗时 |
| **5. 过滤** | 按通过率分桶，剔除改测试等 hacking 轨迹，去重 | SFT 集 + RL 题库 | 人工抽检 50 条无明显问题 |
| **6. 训练** | 小模型做 SFT，有余力再在中等难度题上跑 RL | checkpoint | 训练曲线正常 |
| **7. 评测与消融** | 对比过滤前后、不同任务来源的效果 | 一张配方对比表 | 至少一个结论能在评测上复现 |

进度清单：

- [ ] 固定 eval 并跑出 baseline
- [ ] 20 个仓库的容器全部建好
- [ ] 造出至少 400 个有效任务
- [ ] 采完轨迹并完成 hacking 审计
- [ ] 完成一轮 SFT 和评测
- [ ] 写出一页结论：哪一步对分数影响最大

---

## 附录：论文链接总表

> 按章节排列，正文中引用过的论文都在这里。

| 论文 | 章节 | 要点 |
| :--- | :---: | :--- |
| **[FineWeb](https://arxiv.org/abs/2406.17557)** | 一 | 网页清洗与质量分类器消融 |
| **[DCLM](https://arxiv.org/abs/2406.11794)** | 一 | 标准化数据消融流程 |
| **[Nemotron-CC](https://arxiv.org/abs/2412.02595)** | 一 | 分类器集成 + 改写 |
| **[FinePhrase](https://arxiv.org/abs/2604.13977)** | 一 | 改写策略系统对比 |
| **[BeyondWeb](https://arxiv.org/abs/2508.10975)** | 一 | 万亿级合成预训练经验 |
| **[RePro](https://arxiv.org/abs/2510.10681)** | 一 | RL 训练忠实改写器 |
| **[FineInstructions](https://arxiv.org/abs/2601.22146)** | 一 | 预训练规模的指令数据 |
| **[Textbooks Are All You Need](https://arxiv.org/abs/2306.11644)** | 一 | 合成教科书数据 |
| **[Mid-training 综述](https://arxiv.org/abs/2510.23081)** | 一 | mid-training 合成方法 |
| **[Self-Instruct](https://arxiv.org/abs/2212.10560)** | 二 | 指令自扩写 |
| **[WizardLM / Evol-Instruct](https://arxiv.org/abs/2304.12244)** | 二 | 指令进化 |
| **[Magpie](https://arxiv.org/abs/2406.08464)** | 二 | 无种子指令合成 |
| **[Persona Hub](https://arxiv.org/abs/2406.20094)** | 二 | 10 亿 persona 多样性 |
| **[Tülu 3](https://arxiv.org/abs/2411.15124)** | 二 | 全公开后训练配方 |
| **[OpenThoughts](https://arxiv.org/abs/2506.04178)** | 二 | 推理数据配方消融 |
| **[LIMO](https://arxiv.org/abs/2502.03387)** | 二 | 少量精选推理数据 |
| **[s1](https://arxiv.org/abs/2501.19393)** | 二 | 1000 条样本 + 测试时扩展 |
| **[SERA](https://arxiv.org/abs/2601.20789)** | 二 / 五 | 软验证 coding 数据 |
| **[文本与代码合成数据综述](https://arxiv.org/abs/2503.14023)** | 二 | 综述 |
| **[合成数据质量评估综述](https://arxiv.org/abs/2601.17717)** | 二 | 质量与可信度评估 |
| **[DeepSeek-R1](https://arxiv.org/abs/2501.12948)** | 三 | 规则 reward + 大规模 RL |
| **[Rubrics as Rewards](https://arxiv.org/abs/2507.17746)** | 三 | rubric 作为 reward |
| **[DAPO](https://arxiv.org/abs/2503.14476)** | 三 | 动态采样过滤难度 |
| **[Skywork-OR1](https://arxiv.org/abs/2505.22312)** | 三 | 数学 + 代码 RL 数据 |
| **[Big-Math](https://arxiv.org/abs/2502.17387)** | 三 | 可验证数学题清洗 |
| **[Expert-Guided Rubrics](https://arxiv.org/abs/2610.26932)** | 三 | 专家 rubric 密集奖励 |
| **[EnvScaler](https://arxiv.org/abs/2601.05808)** | 四 | 程序化工具环境合成 |
| **[Agent World Model](https://arxiv.org/abs/2602.10090)** | 四 | 1000 个代码驱动环境 |
| **[Agent-World](https://arxiv.org/abs/2604.18292)** | 四 | 近 2000 个真实世界环境 |
| **[Qwen-AgentWorld](https://arxiv.org/abs/2606.24597)** | 四 | 语言世界模型 |
| **[APIGen-MT](https://arxiv.org/abs/2504.03601)** | 四 | 多轮 agent-用户交互合成 |
| **[τ²-bench](https://arxiv.org/abs/2506.07982)** | 四 | 带状态环境 + 用户模拟 |
| **[Kimi K2](https://arxiv.org/abs/2507.20534)** | 四 | 大规模工具调用数据 |
| **[Mock Worlds, Real Skills](https://arxiv.org/abs/2601.22511)** | 四 | 模拟环境 + rubric reward |
| **[EnvCraft](https://arxiv.org/abs/2609.05576)** | 四 | 沙箱隔离环境合成 |
| **[CompoWorld](https://arxiv.org/abs/2609.33665)** | 四 | 组合式环境扩展 |
| **[Envs-FORGE](https://arxiv.org/abs/2608.14312)** | 四 | reward 对齐的环境合成 |
| **[OS-Genesis](https://arxiv.org/abs/2412.19723)** | 四 | GUI 反向任务合成 |
| **[Agentic Environment Engineering 综述](https://arxiv.org/abs/2606.12191)** | 四 | 环境工程综述 |
| **[Scaling Environments 综述](https://arxiv.org/abs/2511.09586)** | 四 | 环境扩展综述 |
| **[SWE-bench](https://arxiv.org/abs/2310.06770)** | 五 | 任务格式源头 |
| **[SWE-Gym](https://arxiv.org/abs/2412.21139)** | 五 | 首个 SWE 训练环境 |
| **[SWE-smith](https://arxiv.org/abs/2504.21798)** | 五 | 5 万个 bug 注入任务 |
| **[R2E-Gym](https://arxiv.org/abs/2504.07164)** | 五 | 程序化环境 + 混合 verifier |
| **[SWE-rebench V2](https://arxiv.org/abs/2602.23866)** | 五 | 多语言 SWE 任务采集 |
| **[OpenSWE](https://arxiv.org/abs/2603.13023)** | 五 | 4.5 万个开源 Docker 环境 |
| **[CodeMidas](https://arxiv.org/abs/2609.22068)** | 五 | 从源码造 RL 环境 |
| **[From Repositories to Training Environments](https://arxiv.org/abs/2611.21152)** | 五 | 整仓重建 + 环境演化 |
| **[SWE-World](https://arxiv.org/abs/2602.03419)** | 五 | 无 Docker 训练 |
| **[OriGent](https://arxiv.org/abs/2611.38637)** | 五 | 硬件工程环境合成 |
| **[Nemotron-Terminal](https://arxiv.org/abs/2602.21193)** | 五 | 终端数据工程 |
| **[Terminal-World](https://arxiv.org/abs/2605.20876)** | 五 | 以 skill 为单元合成 |
| **[SETA](https://arxiv.org/abs/2607.10891)** | 五 | 可验证终端 RL 环境 |
| **[Meta-Task](https://arxiv.org/abs/2607.27929)** | 五 | 把出题本身做成任务 |
| **[TermiGen](https://arxiv.org/abs/2602.07274)** | 五 | 多 agent 终端环境合成 |
| **[LiteCoder-Terminal](https://arxiv.org/abs/2605.29559)** | 五 | 长程终端环境 |
| **[Endless Terminals](https://arxiv.org/abs/2601.16443)** | 五 | 终端 RL 环境扩展 |
| **[TMax](https://arxiv.org/abs/2606.23321)** | 五 | 终端 agent 简单配方 |
| **[Learning Generalizable Behaviors for Terminal Agents](https://arxiv.org/abs/2608.22631)** | 五 | 环境设计与泛化 |
| **[FrogNano](https://arxiv.org/abs/2609.07925)** | 五 | 在线任务合成 |
| **[Self-play SWE-RL](https://arxiv.org/abs/2512.18552)** | 五 | 自博弈注入 / 修复 bug |
| **[SWE-growth](https://arxiv.org/abs/2611.23876)** | 五 | teacher 引导的自博弈 |
| **[SWE-Playground](https://arxiv.org/abs/2512.12216)** | 五 | 从零合成项目与任务 |
| **[Agentic Rubrics](https://arxiv.org/abs/2601.04171)** | 五 | 免执行的 SWE verifier |
| **[Rubric GRM](https://arxiv.org/abs/2604.16335)** | 五 | rubric 生成式奖励模型 |
| **[SWE-TRACE](https://arxiv.org/abs/2604.14820)** | 五 | rubric 过程奖励 |
| **[SpecBench](https://arxiv.org/abs/2605.21384)** | 五 | 测量 reward hacking |
| **[Signed RL Environments](https://arxiv.org/abs/2611.39532)** | 五 | 命令签名保证 reward 完整性 |
| **[FeatureBench](https://arxiv.org/abs/2602.10975)** | 五 | feature 级任务 |
| **[SWE-EVO](https://arxiv.org/abs/2512.18470)** | 五 | 代码库演化任务 |
| **[LongCLI-Bench](https://arxiv.org/abs/2602.14337)** | 五 | 长程 CLI 编程 |
| **[KAT-Coder-V2](https://arxiv.org/abs/2603.27703)** | 五 | scaffold 多样化 |
| **[MiMo-V2.6](https://arxiv.org/abs/2610.11959)** | 五 | 环境与 harness 规模化 |
| **[Darwin Gödel Machine](https://arxiv.org/abs/2505.22954)** | 五 | 开放式自改进 |
| **[SICA](https://arxiv.org/abs/2504.15228)** | 五 | 自改进 coding agent |
| **[SIFT](https://arxiv.org/abs/2609.19526)** | 五 | 低成本评估自修改 |
| **[Evaluation-Free RSI](https://arxiv.org/abs/2611.21056)** | 五 | 不跑下游评估的 RSI |
| **[Hyperagents](https://arxiv.org/abs/2603.19461)** | 五 | 跨领域自改进 |
| **[RSI 综述](https://arxiv.org/abs/2607.07663)** | 五 | 有界 vs 开放式 RSI |
| **[Terminal-Bench 2.0](https://arxiv.org/abs/2601.11868)** | 榜单 | 终端评测 |
| **[SWE-Bench Pro](https://arxiv.org/abs/2509.16941)** | 榜单 | 企业级 SWE 评测 |
| **[SWE-Bench Pro V2](https://arxiv.org/abs/2610.24206)** | 榜单 | 修订后的公开集 |
| **[SWE-Bench Pro Verified](https://arxiv.org/abs/2609.08149)** | 榜单 | 人工核验版 |
