# Phase 0 environment lock

## KDRA repository

- Commit: `bac967f120e33323be51035fcc106b38d198006e`
- Branch at audit time: `master`
- Local user configuration: `llm_config.yaml` modified; secrets are not recorded here.

## KDRA development runtime

```text
OS: Windows
Python: 3.12.13
GPU: NVIDIA GeForce RTX 5070 Ti (16 GB class)
Driver: 596.49
Driver-reported CUDA support: 13.2
PyTorch: 2.13.0+cu130
PyTorch CUDA runtime: 13.0
```

Validated local capabilities:

- Editable KDRA package import.
- PDF/text ingestion dependencies.
- Dummy extraction and comparison.
- CUDA BGE embedding with `BAAI/bge-small-en-v1.5`.
- DeepSeek OpenAI-compatible JSON request.
- Instructor/Pydantic structured output.
- LangGraph `search_kg` tool call and observation injection.

## Search-R1 repository

- Repository: `https://github.com/PeterGriffinJin/Search-R1.git`
- Commit: `598e61bd1d36895726d28a8d06b3a15bed19f5d3`
- Bundled veRL version: `0.1`
- Declared Transformers: `<4.48`
- Declared vLLM constraint: `<=0.6.3`
- Phase 0 Search-R1 compatibility lock: `vLLM 0.6.3` (source-audit target; not installed in the Windows KDRA environment)
- Declared TensorDict: `<0.6`

The Search-R1 dependencies are source-audit locks, not the future Qwen3.5 runtime lock. `vLLM 0.6.3` is selected because it is the newest bundled adapter under `verl/third_party/vllm/vllm_v_0_6_3` and the upper bound declared by the locked repository.

## Future Linux training runtime

Phase 0 deliberately does not install veRL or vLLM. The Qwen3.5-compatible Linux/WSL2 environment must be resolved and frozen during Phase 3 because:

1. the bundled Search-R1 stack is Qwen2.5-era;
2. Qwen3.5 requires newer model and rollout support;
3. vLLM/veRL training is not supported as a stable Windows-native workflow.

The Phase 3 lock must record exact values for:

```text
Linux distribution / container digest
NVIDIA driver
CUDA runtime
Python
PyTorch
Transformers
veRL commit/version
vLLM or SGLang version
FlashAttention/Liger/FSDP settings
Qwen3.5 model revision
```

No nightly or `main` dependency may be used without recording the exact commit or wheel build.
