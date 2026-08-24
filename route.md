# KDRA → KDRA-RL 总体改造方案

> 本文档是 KDRA-RL 后续升级的实施基线。升级必须遵循 Phase 0 → Phase 7 的顺序；每一阶段满足测试与完成标准后，才能进入下一阶段。除非本文档经过明确评审和更新，不得提前扩大 Action Space、重写现有 KDRA 核心模块或直接启动大规模 RL 训练。

## 0. 总体结论

当前 KDRA 已经具备“LLM + Vector Retrieval + Knowledge Graph + LangGraph ReAct”的基础，但还没有可训练的 RL Environment、显式 trajectory、稳定的结构化 observation、reward 或训练接口。

最合适的第一步不是改写现有 `ResearchAssistant`，而是在现有检索组件外增加一个轻量、独立、无 LangGraph 依赖的 `KDRAEnvironment`。先跑通：

```text
Policy → Action → KDRAEnvironment → Observation → Policy
```

然后再用 Search-R1 rollout 适配它。

当前工作区状态：

- 存在 KDRA。
- 不存在 Search-R1。
- 不存在 DeepResearcher。
- 没有 git submodule。
- 因而 Search-R1 的真实代码位置必须等目标仓库加入工作区并锁定 commit 后再完成源码级审计，禁止凭印象虚构其内部路径。

---

## A. 当前 KDRA 的真实架构

### A.1 总体调用关系

当前存在两条相对独立的流程。

```text
离线知识构建

PDF / TXT / MD
  → PaperIngestor
  → PaperChunk[]
  → PaperExtractor
  → PaperExtraction[]
  ├→ VectorRetriever.index()
  └→ GraphBuilder.build_subgraph()
       → GraphStorage.merge()
       → knowledge_graph.json
```

```text
在线问答

question + KnowledgeGraph + PaperExtraction[]
  → KDRAPipeline.answer_question()
  → ResearchAssistant.answer()
  → optional QueryPlan
  → LangGraph create_react_agent()
  → search_vector / search_kg / compare_nodes
  → final answer
```

### A.2 模块、文件与职责

| 模块 | 真实文件 | 当前职责 | KDRA-RL 相关性 |
|---|---|---|---|
| 总编排器 | `kdra/pipeline/orchestrator.py` | 文档处理、抽取、索引、建图、QA 入口 | 负责装配数据，但不应成为 RL Environment |
| Agent / Planner | `kdra/core/reasoning/qa.py` | 规划提示、注册工具、创建 ReAct agent、执行回答 | 可作为 baseline，不适合直接充当训练环境 |
| QA Planner schema | `kdra/core/reasoning/qa.py` | `QueryPlan` 和 `QA_SubTask` 结构化规划 | 当前只生成文字计划，不执行显式 DAG |
| LangGraph 工具循环 | `kdra/core/reasoning/qa.py` | `create_react_agent()` 多轮工具调用 | 推理 baseline；与 Search-R1 rollout 是替代关系 |
| Vector Tool | `kdra/core/reasoning/qa.py` | 调用 retriever 并拼接文本 observation | 应下沉为可复用 adapter |
| Graph Tool | `kdra/core/reasoning/qa.py` | 对内存 KG 边做 substring matching 和一跳展开 | 应下沉为可复用 adapter |
| Graph Comparison | `kdra/core/reasoning/qa.py` | 两个节点的邻居交集 | Phase 1 暂不暴露给 policy |
| Vector Retriever | `kdra/core/retrieval/vector.py` | BGE embedding、内存 numpy cosine search | 可直接通过 adapter 复用 |
| Retriever Interface | `kdra/core/retrieval/base.py` | `index()`、`retrieve()` 抽象接口 | 是 Vector adapter 的稳定边界 |
| KG Builder | `kdra/core/kg/builder.py` | 从抽取结构生成 paper/method/dataset/concept/metric 图 | 保持独立，不进入 rollout |
| KG Storage | `kdra/core/kg/storage.py` | KG JSON 保存、加载、合并 | Environment reset 时加载数据 |
| 核心数据结构 | `kdra/core/schemas/base.py` | Chunk、Extraction、KG Node/Edge | 应复用并增加 RL 专用 schema |
| LLM 抽象 | `kdra/core/reasoning/engine.py` | OpenAI-compatible 同步生成与结构化生成 | 保留给原系统；RL rollout 用 vLLM/veRL |
| 评估器 | `kdra/evaluation/evaluator.py` | LLM faithfulness/relevance 评价 | 适合离线 evaluation，不宜直接当首版 reward |
| 外部搜索 | `kdra/core/retrieval/external.py` | arXiv 搜索与 PDF 下载 | Phase 5 后才考虑 |

### A.3 Planner 和 QA DAG 的准确判断

当前确实存在：

- `QA_SubTask`。
- `QueryPlan`。
- `graph_first` / `vector_first` / hybrid 规划。
- LangGraph ReAct tool loop。

但不存在：

- 持久化或显式执行的 QA DAG。
- subtask dependency graph。
- DAG scheduler。
- 可从外部逐步执行的 Agent state。
- 环境级 `reset()` / `step()`。
- 可训练 trajectory。

Planner 在 `qa.py` 中生成 `QueryPlan` 后，将其格式化成字符串注入 `enhanced_question`；之后仍由 ReAct agent 自主调用工具。因此它是“plan-conditioned ReAct”，不是静态 QA DAG 执行器。

### A.4 当前 Evidence 如何保存

当前有三种不同层次，尚未统一：

1. 抽取证据：`PaperExtraction.evidence_spans`，持久化于 `output/extractions.json`。
2. 向量检索证据：`PaperChunk` 及 score，在 `_search_vector()` 中临时转为字符串。
3. Agent observation：LangGraph `ToolMessage.content`，仅在一次 `agent.invoke()` 返回的 messages 内存在；当 `return_contexts=True` 时可抽取成字符串列表。

目前没有稳定的 `Evidence` ID、统一 provenance、trajectory evidence reference 或跨 episode evidence pool。

### A.5 现有实现对 RL 的直接阻碍

- Vector index 只保存在进程内存；项目重启后不会从 `knowledge_graph.json` 自动恢复 chunk index。
- 增量处理时只对本轮新增 chunks 调用 `index()`，而 `VectorRetriever.index()` 会用新 chunks 覆盖旧索引，不是完整持久索引。
- Graph search 是 `ResearchAssistant` 私有方法，和 LangGraph agent 生命周期耦合。
- Graph search 返回自由文本，顺序和长度不够稳定。
- `ResearchAssistant` 将 `kg`、`extractions` 写入实例字段；并发 rollout 时可能发生 episode 状态串扰。
- LLM、planner、tool loop、observation formatting 都集中在一个 `answer()` 方法中。
- 当前 dependency metadata 不完整：`langgraph`、`langchain-openai`、`sentence-transformers`、`numpy`、`instructor`、`arxiv` 等没有全部进入正式依赖。
- `kdra/core/kg/storage.py` 使用 `Set`，但未导入 `Set`，在相关路径上可能产生运行时错误。
- `test_qa_planner.py` 依赖真实 LLM 配置，不是隔离、可重复的单元测试。

这些问题不要求立即重构，但 Phase 1 前必须明确隔离。

---

## B. Search-R1 架构状态与接入要求

本地没有 Search-R1，因此不能提供可信的真实文件路径、类名和 commit-specific 调用链。

在导入 Search-R1 后，应锁定一个 commit，并实际定位以下实现：

| 能力 | 必须定位的真实入口 |
|---|---|
| training | 训练主入口、config 解析、worker 初始化 |
| veRL | trainer、actor、critic、reference policy 的扩展位置 |
| rollout | 单轮/多轮 generation loop |
| search environment | tool 执行入口和 backend 接口 |
| tool parsing | action tag/parser/invalid-action handling |
| observation injection | tool result 如何拼回 prompt/token sequence |
| trajectory | prompt、response、mask、reward、metadata 如何表示 |
| reward | answer reward、format reward、batch reward 接口 |
| dataset | query、answer、metadata 的 preprocessing/schema |
| vLLM | rollout engine、sampling 参数、distributed worker 关系 |

接入前尤其要确认：

- Search-R1 是否将 tool 名硬编码为 `search`。
- 是否只支持一个 `<search>query</search>` 语法。
- tool result 是否假设为纯文本。
- rollout mask 是否只对 assistant token 计算 loss。
- 多轮生成是否在 worker 内同步执行 tool。
- reward 是否只接受最终 answer，还是能看到完整 trajectory。
- episode 结束条件是否与 `ANSWER` action 兼容。
- Ray/veRL worker 是否能安全加载 KDRA 的 embedding/KG 资源。

在没有这一步源码审计前，不得复制或修改 Search-R1 代码。

---

## C. KDRA、Search-R1 与 KDRA-RL 的 Mapping

| KDRA 当前组件 | Search-R1 侧概念 | KDRA-RL 目标组件 |
|---|---|---|
| `BaseRetriever.retrieve()` | Search backend | `VectorSearchAdapter` |
| `ResearchAssistant._search_vector()` | Tool execution | 下沉为 `VectorSearchTool` |
| `ResearchAssistant._search_kg()` | 无直接对应或单 search backend | `GraphSearchTool` |
| `KnowledgeGraph` | Search corpus / environment data | Episode-scoped read-only knowledge source |
| `PaperChunk` | Search result document | `EvidenceItem` |
| `ToolMessage.content` | Observation | `Observation` schema + serializer |
| `QueryPlan` | Policy reasoning/context | 后期 `ResearchPlanState` |
| `QA_SubTask` | trajectory 中的中间计划 | 后期 adaptive task node |
| `ResearchAssistant` | Search agent | 原 KDRA baseline |
| `create_react_agent()` | Multi-turn rollout | inference baseline；训练时由 Search-R1 rollout 替代 |
| `OpenAIEngine` | Policy inference backend | 保留用于原系统；训练 policy 由 vLLM/veRL 管理 |
| 无 | Action parser | `KDRAActionParser` |
| 无 | Episode state | `KDRAState` |
| 无 | Trajectory | `KDRATrajectory` / Search-R1 adapter |
| 无 | Reward | `KDRARoutingReward` |
| 无 | PPO/GRPO trainer | Search-R1/veRL integration layer |

关键边界：

```python
observation = environment.step(action)
```

Search-R1 不应依赖 `KnowledgeGraph`、`VectorRetriever`、LangGraph 或文档解析的内部实现。

---

## D. 推荐的新架构

以当前仓库规模，采用以下最小侵入结构：

```text
kdra/
├─ core/
│  ├─ retrieval/               # 保持现有实现
│  ├─ kg/                      # 保持现有实现
│  └─ reasoning/
│     └─ qa.py                 # 原 KDRA baseline，首轮尽量不改
│
├─ rl/
│  ├─ __init__.py
│  ├─ schemas.py               # Action/Observation/State/Evidence/StepResult
│  ├─ environment.py           # reset/step/budget/termination
│  ├─ parser.py                # policy text → typed action
│  ├─ observation.py           # 稳定、限长、可序列化 observation
│  ├─ reward.py                # 首版 answer/format/search-cost
│  │
│  ├─ tools/
│  │  ├─ base.py               # ResearchTool protocol
│  │  ├─ vector.py             # BaseRetriever adapter
│  │  └─ graph.py              # KnowledgeGraph adapter
│  │
│  ├─ rollout/
│  │  ├─ local.py              # 不依赖 RL 的 inference rollout
│  │  └─ search_r1.py          # Search-R1 trajectory/env adapter
│  │
│  ├─ training/
│  │  ├─ dataset.py
│  │  └─ configs/              # 后续 veRL/GRPO 配置
│  │
│  └─ evaluation/
│     ├─ routing.py
│     └─ metrics.py
│
└─ tests/
   └─ rl/
      ├─ test_parser.py
      ├─ test_vector_tool.py
      ├─ test_graph_tool.py
      ├─ test_environment.py
      ├─ test_rollout.py
      └─ test_reward.py
```

### D.1 第一版 Action Space

严格限制为：

```text
VECTOR_SEARCH(query)
GRAPH_SEARCH(entity)
ANSWER(answer)
```

暂不加入 `READ_DOCUMENT`。当前 `PaperChunk` 已经是检索返回的主要证据单位，仓库也没有稳定的 `DocumentStore.read(doc_id)` API。

推荐使用 JSON action：

```json
{"action":"VECTOR_SEARCH","query":"..."}
{"action":"GRAPH_SEARCH","entity":"..."}
{"action":"ANSWER","answer":"..."}
```

内部必须立即转为 typed schema。Parser 可在接入 Search-R1 时兼容其原始 tag，但 Environment 只接收 typed action。

### D.2 核心 schema

```text
KDRAState
├─ episode_id
├─ question
├─ steps[]
├─ evidence_pool
├─ remaining_search_budget
├─ remaining_token_budget
├─ done
└─ final_answer

Observation
├─ action_type
├─ status
├─ evidence[]
├─ display_text
├─ error_code
├─ cost
└─ truncated

EvidenceItem
├─ evidence_id
├─ source_type        vector | graph
├─ source_id          chunk_id / node_id / edge_id
├─ paper_id
├─ content
├─ score
├─ provenance
└─ metadata
```

`display_text` 提供给 policy；结构化字段用于 reward、debug、evaluation。不得只保留字符串。

### D.3 Policy Model 路线

KDRA-RL 主线采用 Qwen3.5，不再以 Qwen2.5 或 Qwen3-1.7B 作为默认训练模型。

```text
Phase 1–2：Mock Policy
            ↓
Phase 3：Qwen/Qwen3.5-0.8B
         验证 tokenizer、action parser、rollout 与 tool interaction
            ↓
Phase 4：Qwen/Qwen3.5-2B + LoRA GRPO
         在 RTX 5070 Ti 16GB 上跑通 RL 闭环
            ↓
迁移大 GPU：Qwen/Qwen3.5-4B 或 Qwen/Qwen3.5-9B
            ↓
远期规模化：Qwen3.8-27B（不属于当前单卡阶段）
```

选型原则：

- `Qwen3.5-0.8B` 仅用于低成本协议和训练脚本 smoke test，不作为主要效果模型。
- `Qwen3.5-2B` 是当前 5070 Ti 的闭环主模型，采用 bf16、LoRA、短上下文、小 rollout group 和必要的 CPU offload。
- `Qwen3.5-4B/9B` 是迁移大显存 GPU 后的正式扩展模型；模型切换不得改变 Action、Environment、Observation、Reward 或 Dataset 协议。
- `Qwen3.8` 虽然更新，但当前官方小参数版本不足，27B 不适合 16GB 显卡，暂不进入当前实施范围。
- Qwen2.5-3B/7B 仅保留为 Search-R1 论文复现和可比性 baseline，不作为 KDRA-RL 主线。

Qwen3.5 是原生多模态架构，但 KDRA-RL 第一阶段只训练文本 Search Policy。推理/rollout 必须启用 text-only 或 `language-model-only` 路径，避免加载不需要的视觉编码与多模态 profiling。

首版本机训练约束：

```yaml
model: Qwen/Qwen3.5-2B
algorithm: GRPO
finetuning: LoRA
precision: bf16
max_prompt_length: 2048
max_response_length: 512
max_search_steps: 3
rollout_n: 2
micro_batch_size: 1
gradient_accumulation_steps: 8
gradient_checkpointing: true
actor_cpu_offload: true
reference_cpu_offload: true
```

上述参数是闭环起点而非最终实验参数。只有在显存、trajectory 正确性和 reward 稳定性验证通过后，才按 `rollout_n: 2 → 4`、`response_length: 512 → 1024`、`search_steps: 3 → 5` 的顺序逐项扩展；每次只改变一个维度。

Qwen3.5 依赖较新的 Transformers、vLLM/SGLang 和 veRL。Phase 0 必须锁定经过验证的具体 commit/wheel/container，不允许训练期间跟随 `main` 或 nightly 漂移。Windows 原生 `kdra` 环境继续用于 KDRA、CUDA embedding 和 Environment 开发；Search-R1/veRL/vLLM 正式闭环应在 WSL2 Ubuntu、原生 Linux 或云端 Linux 环境执行。

---

## E. 端到端数据流

```text
1. Dataset
   question + reference answer + optional routing metadata
             │
             ▼
2. Search-R1 / Local Policy Rollout
   根据当前 prompt/state 生成 action text
             │
             ▼
3. KDRAActionParser
   action text → VectorSearch | GraphSearch | Answer
             │
             ▼
4. KDRAEnvironment.step()
   检查合法性、预算、episode 状态
             │
       ┌─────┴──────┐
       ▼            ▼
5a. Vector Tool   5b. Graph Tool
 BaseRetriever     KnowledgeGraph
 .retrieve()       traversal
       │            │
       └─────┬──────┘
             ▼
6. ObservationBuilder
   结构化证据 → 去重、排序、截断、稳定文本
             │
             ▼
7. Environment State
   action history + evidence pool + remaining budget
             │
             ▼
8. Policy Observation
   拼入下一轮 generation context
             │
             ▼
9. 重复 2–8，直到 ANSWER / budget exhausted
             │
             ▼
10. Trajectory Adapter
   Search-R1/veRL 所需 token、mask、metadata、tool steps
             │
             ▼
11. Reward
   answer reward + format reward - λ × search calls
             │
             ▼
12. GRPO/PPO
   Search-R1 / veRL trainer 更新 policy
```

Environment 不执行 LLM；Policy 不直接访问 Retriever；Reward 不靠解析自由文本日志获取工具次数。

---

## F. 分阶段 TODO

### Phase 0：补全源码审计与可复现实验基线

状态：**已完成**。

完成记录：

- KDRA commit：`bac967f120e33323be51035fcc106b38d198006e`。
- Search-R1 官方仓库：`third_party/Search-R1`。
- Search-R1 commit：`598e61bd1d36895726d28a8d06b3a15bed19f5d3`。
- Search-R1 bundled veRL：`0.1`；Phase 0 vLLM compatibility lock：`0.6.3`。
- Search-R1 源码 mapping：`docs/search_r1_code_map.md`。
- KDRA 架构基线：`docs/kdra_rl_architecture.md`。
- 环境锁定记录：`docs/phase0_environment_lock.md` 与 `environment.phase0.yml`。
- 可重复 baseline：`scripts/phase0_baseline.py`。
- 验收结果：`docs/phase0_baseline_results.json`。
- 已验证 ingestion、dummy extraction、KG build/query、CUDA BGE vector retrieval。
- 已确认当前 VectorRetriever 新进程无法恢复索引，Phase 1 不得把内存索引描述成持久化检索服务。
- 本阶段未实现 Environment、Action、Reward、Search-R1 adapter 或 RL training。

目标：

- 锁定 KDRA 当前行为。
- 将 Search-R1 加入工作区并锁定 commit。
- 完成 Search-R1 的真实源码 mapping。
- 不做 RL。

修改文件：

- 暂不修改核心代码。

新增建议：

- `docs/kdra_rl_architecture.md`
- `docs/search_r1_code_map.md`
- dependency lock/environment 文件。

测试：

- 运行现有 KDRA ingest、vector QA、graph QA。
- 记录固定问题的 tool traces、答案和耗时。
- 验证新进程中 vector index 的实际可用性。

完成标准：

- 两个仓库 commit、Python/CUDA/torch/veRL/vLLM 版本均锁定。
- Search-R1 的 trainer、rollout、parser、reward、dataset 真实路径完成审计。
- 至少一组 KDRA baseline 可重复运行。

### Phase 1：Environment Abstraction

状态：**已完成**。

完成记录：

- 新增 `kdra/rl/schemas.py`：严格 typed Action、Evidence、Observation、State 与 StepResult。
- 新增 `kdra/rl/parser.py`：只接受单个合法 JSON action，拒绝额外字段和多 action 输出。
- 新增 `kdra/rl/observation.py`：稳定序列化、证据去重、数量/内容/总长度截断。
- 新增 `VectorSearchTool`：复用现有 `BaseRetriever`，输出结构化 chunk evidence。
- 新增 `GraphSearchTool`：对现有 `KnowledgeGraph` 建立只读 adjacency index，支持 relation filter 和稳定 edge evidence。
- 新增 `KDRAEnvironment.reset()/step()`：支持 search budget、evidence pool、ANSWER 终止、预算终止和 done 后保护。
- 原 `ResearchAssistant`、LangGraph、KDRAPipeline、ingestion、KG builder 和 retriever 未被改写。
- `kdra.rl` 导入不加载 LangGraph、LangChain、Search-R1、veRL、vLLM 或在线 LLM。
- Phase 1 说明：`docs/phase1_environment.md`。
- 验收：`python -m pytest kdra/tests/rl -q`，21 tests passed。
- 本阶段未实现 rollout、trajectory exporter、reward、Qwen 或训练逻辑。

目标：

- 不训练。
- 把 Vector/KG 能力暴露为统一、同步、typed API。
- 原 `ResearchAssistant` 行为保持不变。

新增文件：

- `kdra/rl/schemas.py`
- `kdra/rl/environment.py`
- `kdra/rl/parser.py`
- `kdra/rl/observation.py`
- `kdra/rl/tools/base.py`
- `kdra/rl/tools/vector.py`
- `kdra/rl/tools/graph.py`
- 对应单元测试。

可能的小幅修改：

- `qa.py` 后续可改为复用 adapter，但 Phase 1 不必立即改。
- `pyproject.toml` 补全依赖组。

依赖：

- `BaseRetriever`。
- `PaperChunk`。
- `KnowledgeGraph`。

测试：

- parser valid/invalid action。
- vector 和 graph adapter 独立测试。
- budget exhaustion。
- action after done。
- deterministic observation。
- evidence deduplication/truncation。
- 两个 environment 实例并发时无状态串扰。

完成标准：

```python
state = env.reset(question)
result = env.step(VectorSearchAction(...))
result = env.step(GraphSearchAction(...))
result = env.step(AnswerAction(...))
```

完全不依赖 LangGraph 和在线 LLM 即可运行。

### Phase 2：本地多轮 inference rollout

状态：**已完成**。

完成记录：

- 新增 `kdra/rl/rollout/local.py`：同步 `PolicyClient` 协议、本地多轮 runner 和安全调用上限。
- 新增 `DeterministicMockPolicy`：固定执行 vector → graph → answer，用于协议复验。
- 每个 `RolloutStep` 均保存执行前 state、原始 action、可选 typed action、observation、执行后 state 和 cost。
- malformed action 返回 `MALFORMED_ACTION`，不执行工具、不改变 state、不消耗 search budget，并允许下一轮重试。
- 达到 search budget 后由 Phase 1 environment 以 `SEARCH_BUDGET_EXHAUSTED` 自动终止。
- 新增 deterministic trace：排除随机 episode ID 后，相同输入与 mock policy 得到相同 trace。
- 新增 UTF-8 trajectory JSONL exporter/loader，导入时逐行执行 schema 校验，可完整回放检查。
- Phase 2 说明：`docs/phase2_local_rollout.md`。
- 验收：`python -m pytest kdra/tests/rl -q`，27 tests passed。
- 本阶段未加载 Qwen/Search-R1，未实现 reward、GRPO 或任何参数更新。

目标：

- 用一个简单 policy client 跑通完整 trajectory。
- 验证 protocol，不训练。

新增：

- `kdra/rl/rollout/local.py`。
- deterministic/mock policy。
- rollout integration test。
- trajectory JSONL exporter。

测试：

- Mock policy 固定执行 vector → graph → answer。
- malformed action 后能返回受控 observation。
- 达到 search budget 自动结束。
- 每个 episode 可回放。

完成标准：

- trajectory 中每步都有 state/action/observation/cost。
- 同样输入和 mock policy 得到确定性 trace。
- 能导出训练前可检查的数据样本。

### Phase 3：Search-R1 rollout integration

状态：**进行中（兼容层与 Qwen GPU smoke 已完成；分布式 Search-R1 验收待 Linux 训练环境）**。

当前记录：

- 新增 `kdra/rl/rollout/search_r1.py`：三动作 tag parser、typed action 映射、结构化 observation 注入和 batch callback。
- 新增按 episode ID 隔离的 `KDRAEnvironmentRegistry`，避免 rollout worker 内状态串扰。
- 新增 action/tool/invalid/平均步数统计、information span loss mask 和懒加载 `DataProto` adapter。
- 新增 `configs/phase3_rollout.yaml` 与可重复 GPU 脚本 `scripts/phase3_model_smoke.py`。
- `Qwen/Qwen3.5-0.8B` 已以 `Qwen3_5ForCausalLM`、bf16、CUDA text-only 加载并生成合法 `<answer>`，峰值 allocated VRAM 1519.5 MiB。
- `Qwen/Qwen3.5-2B` 已以 `Qwen3_5ForCausalLM`、bf16、CUDA text-only 加载并生成合法 `<vector_search>`，峰值 allocated VRAM 3650.0 MiB。
- 两个 tokenizer 均有官方 chat template；当前 RL suite 40 tests passed。
- vendored Search-R1 `DataProto` 已接受 prompts/responses/input_ids/attention_mask/position_ids/info_mask 与 episode metadata。
- 100 个隔离的 deterministic adapter episode 已完成 vector → graph → answer，无死锁。
- 100 个真实 `Qwen/Qwen3.5-2B` model-generated episode 已完成：100/100 complete、0 unfinished、0 invalid、50 vector、50 graph、100 answer、平均 2 steps、83.804 秒、峰值 allocated VRAM 6073.0 MiB；完整 trace 位于 `output/phase3/qwen35_2b_100episode.json`。
- 阻塞点：vendored Search-R1 锁定 `transformers<4.48`、`vllm<=0.6.3`，当前 Qwen3.5 环境是 Transformers 5.15.1；Windows 环境已安装 Ray/DataProto 依赖但仍无 Qwen3.5-capable vLLM/veRL worker/flash-attn。不得为安装旧栈而降级当前环境。
- 当前仅剩现代 vLLM/veRL worker 内的 tensor mask 与 distributed isolation 验收；Phase 3 记录：`docs/phase3_compatibility.md`。

目标：

- 用 Search-R1 多轮 generation 替换 local rollout driver。
- 暂时仍不更新模型参数。
- 先以 `Qwen/Qwen3.5-0.8B` 完成低成本协议 smoke test，再以 `Qwen/Qwen3.5-2B` 验证正式 inference rollout。

新增/修改：

- `kdra/rl/rollout/search_r1.py`。
- Search-R1 侧最小 environment callback/registry。
- Search-R1 action parser compatibility layer。
- rollout 配置。
- Qwen3.5 text-only / language-model-only 配置与版本锁定记录。

测试：

- 单 GPU、小 batch。
- Qwen3.5-0.8B 与 2B 均能加载正确的 tokenizer/chat template，并在 text-only 模式运行。
- Search-R1 policy 可选择三种 action。
- observation 正确注入下一轮。
- tool/result tokens 与 policy loss mask 正确。
- episode metadata 没有在 distributed worker 间串扰。

完成标准：

- 至少 100 个 episode inference rollout 无死锁。
- trajectory 可被 Search-R1 trainer 数据结构接受。
- tool usage、平均步数、invalid rate 可统计。

### Phase 4：Minimal GRPO

目标：

- 验证 RL 能否学习 Graph/Vector routing。
- 只用 `VECTOR_SEARCH / GRAPH_SEARCH / ANSWER`。
- 在 RTX 5070 Ti 上以 `Qwen/Qwen3.5-2B + LoRA + bf16` 跑通训练闭环。

新增：

- `kdra/rl/reward.py`。
- `kdra/rl/training/dataset.py`。
- GRPO config。
- `qwen3_5_2b_grpo_lora.yaml` 本机闭环配置。
- routing evaluation。

首版 reward：

```text
R = R_answer + R_format - λ × N_search
```

其中：

- `R_answer`：EM/F1 或任务确定的 exact correctness。
- `R_format`：合法 action 的小额 shaping，幅度远小于 answer reward。
- 搜索成本只计算成功执行或按设计同时惩罚非法调用，规则必须固定。

测试：

- reward unit tests。
- 过早 `ANSWER`、无限搜索、非法 action、空 query。
- 过拟合小数据集 sanity check。
- frozen-policy reward reproducibility。
- CUDA OOM recovery、CPU offload 和 rollout/actor 分时占用验证。

完成标准：

- 在 held-out routing set 上优于 random router。
- 不低于简单 heuristic router 的答案质量，或明确展示 accuracy/cost Pareto 改善。
- invalid action rate 收敛至预设阈值。
- 至少一次完整执行 `rollout → reward → backward → optimizer step → checkpoint → reload`。

### Phase 5：Cost-aware evaluation

目标：

- 系统评估 accuracy/cost trade-off。

增加指标：

- EM/F1。
- average search steps。
- graph/vector usage。
- invalid action rate。
- token/tool cost。
- answer-without-evidence rate。
- per-question routing trace。

完成标准：

- Baseline 1–5 使用同一 corpus、query split 和预算。
- 支持 `w/o graph`、`w/o vector`、`w/o cost reward`。

### Phase 6：READ_DOCUMENT 与 WEB_SEARCH

前置条件：

- 先建立真正的 `DocumentStore` 和稳定 `doc_id`。
- Web result 需要 snapshot/cache，避免训练环境非平稳。

Action Space 再扩为：

```text
VECTOR_SEARCH
GRAPH_SEARCH
READ_DOCUMENT
WEB_SEARCH
ANSWER
```

完成标准：

- offline replay 可重现 Web observation。
- 文档读取长度受控。
- reward 不会单纯奖励更多检索。

### Phase 7：Adaptive Research Planning

目标：

- 将现有 prompt-only `QueryPlan` 发展成 episode state 的显式计划。
- 支持增删/重排 task，而不是立即重写原 Planner。

新增动作应逐个评估，例如：

```text
UPDATE_PLAN
REFORMULATE_QUERY
VERIFY_EVIDENCE
```

完成标准：

- plan modification 可审计、可回放。
- 相比固定 plan baseline，在长程任务上有独立增益。
- 此后才考虑 DeepResearcher-style reflection/cross-validation。

---

## G. 风险分析

### G.1 LangGraph 与 Search-R1 rollout 冲突

二者都想拥有 Agent 循环。让它们成为两个并列 driver：

```text
Original baseline: LangGraph → adapters → KDRA tools
RL path: Search-R1 rollout → environment → KDRA tools
```

不能把 Search-R1 rollout 嵌套在 `create_react_agent()` 内，否则 action token、observation token、mask、episode termination 很难准确控制。

### G.2 Search-R1 可能假设只有一个 search tool

如果 parser、rollout 或 reward 硬编码 `<search>`，不得把 graph/vector 隐藏在 query 字符串里。应扩展为 tool registry，或者在 Search-R1 边缘用兼容 parser 映射到统一 typed action。Environment 本身不能依赖 Search-R1 tag。

### G.3 Multi-tool parsing

风险包括一次生成多个 action、JSON 前后带 reasoning、未知 action、缺失参数、`ANSWER` 与 search 同时出现、query 超长或空值。

第一版每一步只允许一个 action。解析失败返回结构化 `INVALID_ACTION` observation，并计入固定 penalty，而不是抛异常终止 worker。

### G.4 Trajectory 格式不匹配

LangGraph messages 不是训练 trajectory 的可靠事实源。需要显式记录：

- raw policy output。
- parsed action。
- environment observation。
- prompt/response token boundaries。
- assistant/tool token masks。
- termination reason。
- cost。
- answer/reference answer。

### G.5 Graph observation 序列化

当前 graph search 基于边遍历和 `set()` 去重，返回顺序可能不稳定。应固定节点/边排序、最大邻居数、node type/relation/source/target 字段、stable IDs、total matches 与 truncation 标志。

### G.6 RL context 过长

Phase 1 即加入：

- 每次 observation 字符/token 上限。
- evidence ID 去重。
- top-k 上限。
- history window。
- evidence pool 与 policy display 分离。
- truncation metadata。

初版不得加入 LLM evidence summarizer，避免引入额外非确定性和成本。

### G.7 KG 查询的同步性能

当前 KG 是 Python list 全边扫描。小图可用于验证，但 distributed rollout 下复杂度和复制成本会放大。初版可在 adapter 初始化时构建只读 adjacency index；后续才考虑专用图数据库。

### G.8 vLLM/veRL 与当前 LLM 调用冲突

`OpenAIEngine`/`ChatOpenAI` 属于原 KDRA inference path；vLLM/veRL 应完全拥有训练 policy。训练 worker 中不得实例化 `ResearchAssistant.llm`。KDRA Environment 只能执行 retrieval，不能调用另一个 LLM。

### G.9 Retriever 对 distributed rollout 不友好

每个 Ray worker 独立加载 BGE 模型会占用显存/内存。小规模阶段可使用 CPU embedding + 每 worker 只读 index，后续再评估独立 retrieval service。Phase 3 前必须基准测试 worker 数量、模型加载时间和内存。

### G.10 Reward exploitation

常见漏洞包括格式分刷分、不搜索直接猜答案、重复相同搜索、超长 answer 提高 overlap、搜索直到偶然命中、reference answer leakage。

控制方式：

- format reward 很小且每 episode 封顶。
- reference answer 永不进入 policy observation。
- 重复 action 去重或额外收费。
- 严格 search budget。
- answer normalization。
- train/test corpus 和 question split 隔离。

### G.11 训练数据不一定真正需要 Graph Search

数据集必须包含：

- graph-efficient questions。
- vector-efficient questions。
- hybrid multi-hop questions。
- answerable-without-search questions。
- 无答案/证据不足问题。

可以提供可用证据路径作为评价 metadata，但不得把 oracle action sequence 直接放进 policy observation。

### G.12 当前 KDRA baseline 的公平性

原 KDRA prompt 已明确指示关系问题 graph-first、细节问题 vector search，因此它是强 heuristic router。实验必须把它作为独立 baseline，并统一 corpus、top-k、search budget、answer model、context window 和 observation 内容。

---

## H. 第一阶段研究设计

核心研究问题：

> Can RL learn adaptive retrieval routing between vector retrieval and knowledge-graph retrieval?

最小设置：

```text
Action:
  VECTOR_SEARCH(query)
  GRAPH_SEARCH(entity)
  ANSWER(answer)

State exposed to policy:
  question
  previous action summaries
  bounded observations
  remaining search budget

Reward:
  normalized EM/F1
  + small valid-final-format reward
  - λ × executed search calls

Maximum search steps:
  3–5
```

模型设置：

```text
协议 smoke test：Qwen3.5-0.8B
本机 RL 闭环：Qwen3.5-2B + LoRA GRPO
大 GPU 正式实验：Qwen3.5-4B / Qwen3.5-9B
论文可比性 baseline：Qwen2.5-3B / Qwen2.5-7B
```

核心对照：

- Vector-only。
- Graph-only。
- Random router。
- KDRA heuristic/plan-conditioned ReAct。
- ReAct without RL。
- Search-R1 single-search baseline。
- KDRA-RL。

必须分类型报告：

```text
graph-efficient subset
vector-efficient subset
hybrid subset
no-search subset
```

只有这样才能证明模型学到的是 retrieval routing，而不是只学会更频繁地调用某一种工具。

---

## I. 执行纪律

后续升级必须遵守：

1. 先完成 Phase 0 中 Search-R1 的真实源码审计，再实现 Environment。
2. 不根据 README 猜测 Search-R1 内部结构；所有 mapping 必须对应锁定 commit 的真实文件和调用链。
3. 首版 Action Space 只能是 `VECTOR_SEARCH`、`GRAPH_SEARCH`、`ANSWER`。
4. 先跑通本地 inference trajectory，再接 Search-R1 rollout，最后才进行 GRPO/PPO。
5. 每一阶段必须有隔离测试、集成测试和明确完成标准。
6. 保留原 KDRA 的 ingestion、extraction、normalization、KG builder、retriever 和 LangGraph baseline。
7. 优先使用 adapter/interface/environment abstraction，避免无必要重构。
8. 未满足当前阶段完成标准时，不进入下一阶段。
9. Search-R1、veRL、vLLM 或 DeepResearcher 的版本变化必须更新本路线文档和源码 mapping。
10. 所有实验必须记录数据版本、模型版本、配置、随机种子、预算和评价指标。
11. 当前主线模型固定为 Qwen3.5；本机闭环使用 2B，0.8B 仅做 smoke test，4B/9B 等迁移大 GPU 后再启用。
12. Qwen3.5 rollout 必须使用文本路径；不得为了当前 Search Policy 加载或训练视觉编码器。
13. Transformers、vLLM/SGLang、veRL 与 Qwen3.5 模型 revision 必须成组锁定，禁止无验证升级 nightly/main。

下一步是完成 Phase 0：把目标 Search-R1 仓库加入工作区并锁定版本，随后产出真实的 Search-R1 源码 mapping 和可重复 KDRA baseline。
