# Phase 3: Search-R1 Rollout Compatibility

## Current status

Phase 3 is in progress. The KDRA compatibility boundary, real multi-turn model
rollouts and vendored `DataProto` acceptance are implemented, but the modern
veRL/vLLM worker path has not run on this Windows workstation.

## Implemented boundary

`kdra/rl/rollout/search_r1.py` provides:

- three Search-R1 action tags mapped to Phase 1 typed actions;
- deterministic KDRA prompt construction;
- structured `<information>` observation injection;
- controlled malformed-action feedback;
- one isolated `KDRAEnvironment` per episode ID;
- a batched callback with active-mask handling;
- vector/graph/answer/invalid and average-step statistics;
- observation-span policy-loss masking;
- lazy validation and construction of Search-R1 `DataProto` fields.

The environment remains independent of Search-R1 tags and distributed runtime
packages.

## Model verification

Both official checkpoints were loaded through `AutoModelForCausalLM`, which
selected `Qwen3_5ForCausalLM` and omitted the vision tower.

| Model | Parameters | Generated action | Peak allocated VRAM |
|---|---:|---|---:|
| `Qwen/Qwen3.5-0.8B` | 752,393,024 | `<answer>OK</answer>` | 1,519.5 MiB |
| `Qwen/Qwen3.5-2B` | 1,881,825,088 | `<vector_search>KDRA</vector_search>` | 3,650.0 MiB |

Both tokenizers are `Qwen2Tokenizer`, contain the official chat template and
have vocabulary size 248,077. Tests used bfloat16, CUDA and deterministic greedy
generation with thinking disabled.

The reproducible command is:

```powershell
conda activate kdra
python scripts/phase3_model_smoke.py --model Qwen/Qwen3.5-0.8B --local-files-only
python scripts/phase3_model_smoke.py --model Qwen/Qwen3.5-2B --local-files-only
```

## Verified protocol behavior

The RL test suite includes 100 isolated deterministic episodes, each executing
vector → graph → answer without deadlock. Their aggregate statistics are:

```json
{
  "total_actions": 300,
  "invalid_actions": 0,
  "invalid_rate": 0.0,
  "vector_searches": 100,
  "graph_searches": 100,
  "answers": 100,
  "completed_episodes": 100,
  "average_steps": 3.0
}
```

The deterministic callback test above remains part of the unit suite. In
addition, `scripts/phase3_model_rollout.py` completed 100 real
`Qwen/Qwen3.5-2B` model-generated episodes:

```json
{
  "episodes": 100,
  "completed": 100,
  "unfinished": 0,
  "deadlock": false,
  "elapsed_seconds": 83.804,
  "gpu_peak_mib": 6073.0,
  "statistics": {
    "total_actions": 200,
    "invalid_actions": 0,
    "invalid_rate": 0.0,
    "vector_searches": 50,
    "graph_searches": 50,
    "answers": 100,
    "completed_episodes": 100,
    "average_steps": 2.0
  }
}
```

The protocol-stress run alternated vector and graph questions. Each generated
search was executed by KDRA, its observation was appended to the Qwen context,
and Qwen generated the answer on the next turn. The complete trace is stored at
`output/phase3/qwen35_2b_100episode.json`.

The vendored `DataProto` is instantiated in the test suite with the Search-R1
fields `prompts`, `responses`, `input_ids`, `attention_mask`, `position_ids`
and `info_mask`, plus episode metadata. This uses `tensordict` 0.14.0 and Ray
2.58.0 without installing the old Search-R1 dependency set.

## Remaining acceptance blocker

The vendored Search-R1 commit pins `transformers<4.48` and `vllm<=0.6.3`.
Qwen3.5 support requires a modern Transformers/vLLM stack. The current Windows
environment has Transformers 5.15.1 but no veRL, Ray, vLLM or flash-attn; the
vendored distributed stack is Linux-oriented. Installing its pinned
requirements into `kdra` would downgrade Transformers and cannot provide the
required Qwen3.5 path.

Phase 3 must remain marked in progress until a Linux environment with modern
Qwen3.5-capable veRL/vLLM runs:

- the same real multi-turn path inside vLLM rollout workers;
- response/tool mask verification on worker-produced tensors;
- distributed worker episode-isolation checks.

Current verification result: `40 passed`; `pip check` reports no broken
requirements.
