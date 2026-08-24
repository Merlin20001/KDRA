# Phase 1: KDRA Environment Abstraction

## Status

Phase 1 is complete. This phase adds a typed, synchronous and episode-safe boundary over existing KDRA retrieval capabilities. It does not contain model rollout, Search-R1 integration, reward or training code.

## Public API

```python
from kdra.rl import (
    AnswerAction,
    GraphSearchAction,
    KDRAEnvironment,
    VectorSearchAction,
)
from kdra.rl.tools import GraphSearchTool, VectorSearchTool

env = KDRAEnvironment(
    vector_tool=VectorSearchTool(retriever),
    graph_tool=GraphSearchTool(knowledge_graph),
    search_budget=3,
)

state = env.reset("Which retrieval source is needed?")
vector_result = env.step(VectorSearchAction(query="retrieval routing"))
graph_result = env.step(GraphSearchAction(entity="paper-1"))
answer_result = env.step(AnswerAction(answer="..."))
```

The environment accepts typed actions only. Raw model output must pass through `KDRAActionParser` before `step()`.

## Modules

| Module | Responsibility |
|---|---|
| `kdra/rl/schemas.py` | Strict actions, evidence, observations, state, step records and results. |
| `kdra/rl/parser.py` | Parses exactly one JSON object into a discriminated action union. |
| `kdra/rl/observation.py` | Deduplicates, truncates and deterministically renders tool evidence. |
| `kdra/rl/tools/base.py` | Synchronous typed research-tool protocol. |
| `kdra/rl/tools/vector.py` | Converts `BaseRetriever.retrieve()` output into typed vector evidence. |
| `kdra/rl/tools/graph.py` | Builds a read-only adjacency index and returns stable graph-edge evidence. |
| `kdra/rl/environment.py` | Owns episode state, budget, evidence pool and termination. |

## Action contract

Only the minimum action space is supported:

```json
{"action":"VECTOR_SEARCH","query":"adaptive retrieval","top_k":4}
{"action":"GRAPH_SEARCH","entity":"paper-1","relation":"USES","top_k":10}
{"action":"ANSWER","answer":"The grounded final answer."}
```

Unknown fields, empty arguments, unknown actions, Markdown fences, multiple JSON objects and non-object JSON are rejected. Search-R1 tag compatibility is intentionally deferred to Phase 3.

## State and termination semantics

- `reset(question)` creates a new episode ID and clears steps/evidence.
- Each accepted search action consumes one search-budget unit, including a configured-tool error; this makes attempted research actions auditable.
- A search action with zero remaining budget terminates with `SEARCH_BUDGET_EXHAUSTED` and is not executed.
- `ANSWER` records the final answer and terminates with reason `ANSWER`.
- An action after termination is not appended or executed and returns `EPISODE_DONE`.
- Returned states are defensive copies; callers cannot mutate internal episode state.
- Token budget is recorded but not consumed in Phase 1 because no tokenizer/rollout owns token accounting yet.

## Evidence contract

Vector evidence records:

```text
chunk/source ID
paper ID
text
retrieval score
rank and section
retriever/query provenance
```

Graph evidence records:

```text
stable edge ID
source/relation/target
source and target node types
paper ID when one endpoint is a paper
query provenance
```

`ObservationBuilder` separates structured evidence from `display_text`. The model-facing display can be bounded without losing provenance used by evaluation and future reward code.

## Compatibility guarantees

- Existing `ResearchAssistant`, LangGraph tools and `KDRAPipeline` are unchanged.
- No LangGraph, LangChain, LLM API, Search-R1, veRL or vLLM dependency is imported by `kdra.rl`.
- `VectorSearchTool` consumes the existing `BaseRetriever` interface.
- `GraphSearchTool` consumes the existing `KnowledgeGraph` schema and does not mutate it.
- The current vector index remains process-local; Phase 1 does not claim persistence.

## Verification

```powershell
conda activate kdra
$env:PYTHONDONTWRITEBYTECODE='1'
python -m pytest kdra/tests/rl -q
```

Result:

```text
21 passed
```

Covered behavior:

- valid/invalid parser inputs;
- vector adapter;
- deterministic graph adapter and relation filtering;
- no-result observation;
- evidence deduplication and truncation;
- full vector → graph → answer episode;
- budget exhaustion;
- action after done;
- unavailable tool errors;
- independent environment instances;
- import without LangGraph/LangChain;
- dependency consistency with `pip check`.

## Deferred to later phases

- Local policy and replayable trajectory export: Phase 2.
- Search-R1 tags and `DataProto` adapter: Phase 3.
- Reward and GRPO: Phase 4.
- Persistent vector store: separate explicit engineering decision; not silently added by Phase 1.
