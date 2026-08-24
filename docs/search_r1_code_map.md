# Search-R1 source map

## Locked revision

- Repository: `https://github.com/PeterGriffinJin/Search-R1.git`
- Workspace path: `third_party/Search-R1`
- Commit: `598e61bd1d36895726d28a8d06b3a15bed19f5d3`
- Commit date: `2025-11-13T15:56:32-06:00`
- Bundled veRL version: `0.1` (`verl/version/version`)

This map is based on the code at the revision above. It must be reviewed again if the revision changes.

## End-to-end training call chain

```text
train_grpo.sh
  -> python -m verl.trainer.main_ppo
  -> main_task(config)
  -> RayPPOTrainer.init_workers()
  -> RayPPOTrainer.fit()
  -> LLMGenerationManager.run_llm_loop()
  -> actor_rollout_wg.generate_sequences()
  -> LLMGenerationManager.execute_predictions()
  -> HTTP retrieval server
  -> observation injection + DataProto trajectory
  -> RewardManager(DataProto)
  -> compute_grpo_outcome_advantage()
  -> actor_rollout_wg.update_actor()
```

## Training and policy optimization

| Concern | Real code location | Responsibility |
|---|---|---|
| GRPO launch recipe | `train_grpo.sh:15-80` | Selects Qwen2.5-3B, GRPO, vLLM, FSDP offload, five agent samples and retrieval endpoint. |
| Hydra/Ray entry | `verl/trainer/main_ppo.py:91-202` | Initializes Ray, tokenizer, actor/rollout/reference workers, reward manager and trainer. |
| Trainer | `verl/trainer/ppo/ray_trainer.py:313` | Owns dataloaders, worker initialization, validation, rollout, reward, advantage and optimizer flow. |
| Agent training loop | `verl/trainer/ppo/ray_trainer.py:654-850` | Repeats prompts, runs multi-turn generation, computes log probabilities and rewards, then updates actor. |
| GRPO advantage | `verl/trainer/ppo/core_algos.py:110-156` | Converts outcome rewards into group-relative advantages. |
| Actor update | `verl/workers/fsdp_workers.py:356` and `verl/workers/actor/dp_actor.py:203` | Executes the policy optimization step. |
| Checkpoints | `verl/trainer/ppo/ray_trainer.py:620-652` | Saves actor and optional critic checkpoints. |

`RayPPOTrainer` is the main integration point. It imports `GenerationConfig` and `LLMGenerationManager` directly at `verl/trainer/ppo/ray_trainer.py:43`, constructs the manager in validation and training, and calls `run_llm_loop()` at lines 515 and 729.

## Multi-turn rollout and trajectory

| Concern | Real code location | Responsibility |
|---|---|---|
| Rollout manager | `search_r1/llm_agent/generation.py:25` | Owns multi-turn state, action parsing, tool execution and observation injection. |
| Main loop | `search_r1/llm_agent/generation.py:220` | Repeatedly generates for active samples, executes actions and updates rolling context. |
| vLLM rollout | `verl/workers/rollout/vllm_rollout/vllm_rollout.py:57,142` | Generates response tensors through the bundled vLLM integration. |
| FSDP rollout worker | `verl/workers/fsdp_workers.py:432` | Wraps rollout generation and weight sharding synchronization. |
| Tensor container | `verl/protocol.py:165` | `DataProto` carries tensor batches, non-tensor metadata and meta information. |
| Trajectory assembly | `search_r1/llm_agent/generation.py:93-167,324-351` | Appends response/observation tokens and builds prompts, responses, masks and positions. |
| Observation loss mask | `search_r1/llm_agent/generation.py:119-167` | Replaces information tokens with pad IDs in `responses_with_info_mask`; trainer later creates the state mask. |

The trajectory is not a list of Python step objects. It is a `DataProto` containing at least:

```text
prompts
responses
input_ids
attention_mask
position_ids
info_mask
```

Episode statistics (`turns_stats`, `active_mask`, `valid_action_stats`, `valid_search_stats`) are stored in `meta_info`.

## Tool calling and parser

| Concern | Real code location | Responsibility |
|---|---|---|
| Response cutoff | `search_r1/llm_agent/generation.py:51-76` | Cuts generation after the first closing `</search>` or `</answer>` tag. |
| Parser | `search_r1/llm_agent/generation.py:407` | Regex-parses exactly one `<search>...</search>` or `<answer>...</answer>` action. |
| Step function | `search_r1/llm_agent/generation.py:353` | Treats answer as terminal, search as non-terminal, and other output as invalid. |
| Invalid observation | `search_r1/llm_agent/generation.py:389-396` | Injects a corrective natural-language message and keeps the episode active. |
| Search request | `search_r1/llm_agent/generation.py:438-458` | POSTs `queries`, `topk`, and `return_scores` to one configured URL. |
| Search serialization | `search_r1/llm_agent/generation.py:460` | Converts returned documents to a single text observation. |

The action space is hard-coded to one search tool plus answer. KDRA-RL must replace or adapt the parser/dispatcher; encoding graph/vector selection inside the query string would prevent clean routing evaluation.

## Retrieval services

| Concern | Real code location | Responsibility |
|---|---|---|
| HTTP retrieval endpoint | `search_r1/search/retrieval_server.py:318-352` | Accepts batched queries and returns results/scores. |
| BM25 and dense backends | `search_r1/search/retrieval_server.py:125-282` | Implements local BM25 and dense retrieval. |
| Standalone retrieval | `search_r1/search/retrieval.py` | Local batch retrieval and corpus/index loading. |
| Index construction | `search_r1/search/index_builder.py` | Builds BM25/FAISS assets. |
| Google backend | `search_r1/search/google_search_server.py` | Online Google search and page fetching. |
| SerpAPI backend | `search_r1/search/serp_search_server.py` | Online SerpAPI-compatible server. |

The rollout only knows the HTTP contract. This is favorable for KDRA: a compatibility endpoint can later delegate to `KDRAEnvironment`, while the environment remains independent of Search-R1 internals.

## Reward

| Concern | Real code location | Responsibility |
|---|---|---|
| Basic reward manager | `verl/trainer/main_ppo.py:32-88` | Decodes trajectory, selects dataset scorer and assigns scalar score to the last response token. |
| Format reward manager | `verl/trainer/main_ppo_format.py:32-92` | Adds structure/final/retrieval-format score parameters. |
| EM scorer | `verl/utils/reward_score/qa_em.py:85` | Extracts the final answer and computes normalized exact match. |
| Structured EM scorer | `verl/utils/reward_score/qa_em_format.py:154` | Validates think/search/information/answer sequence and optionally rewards retrieval containing an answer. |

Reward is outcome-level and stored at the last valid response token. Existing reward code has no graph/vector routing cost and must be extended through a KDRA-specific reward adapter in Phase 4.

## Dataset pipeline

| Concern | Real code location | Responsibility |
|---|---|---|
| QA preprocessing | `scripts/data_process/qa_search_train_merge.py` | Loads FlashRAG datasets, creates tagged search prompts and writes Parquet. |
| Dataset loader | `verl/utils/dataset/rl_dataset.py:58` | Loads Parquet, applies chat template and returns token/non-token fields. |
| Sample schema | `scripts/data_process/qa_search_train_merge.py:51-78` | Emits `data_source`, `prompt`, `ability`, `reward_model.ground_truth`, and `extra_info`. |

KDRA-RL can preserve these outer fields while adding corpus/graph identifiers and routing evaluation metadata. Oracle action sequences must not be exposed to the policy.

## Version and compatibility findings

The locked Search-R1 revision pins a legacy stack:

```text
transformers < 4.48
vllm 0.6.3 (Phase 0 compatibility lock; repository constraint is <= 0.6.3)
tensordict < 0.6
bundled veRL 0.1
```

Its reference recipe targets Qwen2.5. Qwen3.5 requires a newer Transformers/vLLM/veRL stack, so the bundled dependencies cannot be installed into the existing Windows `kdra` environment as-is. Phase 3 must port the small Search-R1 agent loop behavior onto a separately locked Linux training environment rather than mixing the legacy packages into KDRA.

## KDRA-RL integration boundary

The minimum replacement surface is:

```text
LLMGenerationManager.execute_predictions()
LLMGenerationManager.postprocess_predictions()
LLMGenerationManager.batch_search()
```

The target relationship is:

```text
Search-R1 rollout driver
  -> KDRAActionParser
  -> KDRAEnvironment.step(typed_action)
  -> ObservationBuilder
  -> Search-R1-compatible observation tokens
```

The trainer, `DataProto`, rollout workers, GRPO advantage and actor update should remain upstream-owned wherever compatible.
