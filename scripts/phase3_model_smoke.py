"""GPU smoke test for the Phase 3 Qwen3.5 text-only model path."""

from __future__ import annotations

import argparse
import json
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from kdra.rl.rollout.search_r1 import SearchR1ActionParser


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--expected-action", default=None)
    parser.add_argument("--max-new-tokens", type=int, default=48)
    parser.add_argument("--local-files-only", action="store_true")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the Phase 3 model smoke test")
    started = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(
        args.model, local_files_only=args.local_files_only
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=torch.bfloat16,
        low_cpu_mem_usage=False,
        local_files_only=args.local_files_only,
    ).to("cuda").eval()
    requested = args.expected_action or "<answer>OK</answer>"
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": f"Return exactly {requested} and nothing else."}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=args.max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    text = tokenizer.decode(
        output[0, inputs.input_ids.shape[1]:], skip_special_tokens=True
    ).strip()
    action = SearchR1ActionParser().parse(text)
    print(json.dumps({
        "model": args.model,
        "model_class": type(model).__name__,
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "tokenizer_class": type(tokenizer).__name__,
        "chat_template": bool(tokenizer.chat_template),
        "dtype": str(next(model.parameters()).dtype),
        "device": str(next(model.parameters()).device),
        "gpu_peak_mib": round(torch.cuda.max_memory_allocated() / 1024**2, 1),
        "generated": text,
        "parsed_action": action.action.value,
        "elapsed_seconds": round(time.perf_counter() - started, 3),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
