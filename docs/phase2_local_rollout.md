# Phase 2: Local Multi-turn Inference Rollout

## Status

Phase 2 is complete. It validates the full policy-output → action parsing →
environment step → observation → next policy call loop without loading a model
or updating parameters.

## Public API

```python
from kdra.rl import DeterministicMockPolicy, LocalRolloutRunner

runner = LocalRolloutRunner(
    environment=environment,
    policy=DeterministicMockPolicy(answer="A grounded answer."),
)
trajectory = runner.run("How does KDRA use retrieval?")
```

`PolicyClient` is a synchronous protocol whose `generate()` method receives the
question, a defensive state snapshot, and the last environment observation. It
returns exactly one JSON action string. Phase 3 can adapt a real local model to
this boundary without changing Phase 1 tools or environment semantics.

## Trajectory contract

Every `RolloutStep` contains:

- `state`: snapshot immediately before the policy action;
- `action`: raw policy output, including malformed output;
- `parsed_action`: typed action when parsing succeeds, otherwise null;
- `observation`: policy-level observation with controlled parser errors;
- `next_state`: snapshot after execution, or the unchanged state after rejection;
- `cost`: copied from the environment observation; parser rejection costs zero.

The trajectory also records its initial and final state. `deterministic_trace()`
excludes the random episode ID so two runs with the same inputs, tools and mock
policy can be compared directly.

## Error and termination behavior

- A malformed policy output produces `MALFORMED_ACTION` and remains in the
  trajectory. It does not execute a tool, mutate environment state or consume
  search budget; the policy may retry on the next call.
- A search attempted with zero remaining budget is handled by the Phase 1
  environment and terminates with `SEARCH_BUDGET_EXHAUSTED`.
- An `ANSWER` action terminates normally.
- `max_policy_calls` prevents a permanently malformed policy from looping
  forever and raises a clear runtime error. An incomplete trajectory is not
  silently presented as a successful episode.

## JSONL export and replay

```python
from kdra.rl import export_trajectories_jsonl, load_trajectories_jsonl

export_trajectories_jsonl([trajectory], "output/phase2/trajectories.jsonl")
replayed = load_trajectories_jsonl("output/phase2/trajectories.jsonl")
```

Each line is one complete, schema-validated trajectory encoded as deterministic
UTF-8 JSON. Loading validates every record and reports its JSONL line number on
failure. This provides inspectable samples but is not yet a Search-R1 or veRL
training dataset adapter.

## Verification

```powershell
conda activate kdra
$env:PYTHONDONTWRITEBYTECODE='1'
python -m pytest kdra/tests/rl -q
```

Result:

```text
27 passed
```

Phase 2 integration coverage includes fixed vector → graph → answer rollout,
malformed-action recovery, budget termination, deterministic traces, JSONL
round-trip replay and the non-terminating-policy safety limit.

## Deferred to later phases

- Qwen model loading and Search-R1 rollout integration: Phase 3.
- Reward computation and GRPO parameter updates: Phase 4.
- Persistent vector storage remains a separate explicit engineering decision.
