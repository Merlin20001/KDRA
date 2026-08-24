"""Run real Qwen-generated multi-turn episodes through the KDRA adapter."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from kdra.core.retrieval.dummy import DummyRetriever
from kdra.core.schemas import KnowledgeGraph, PaperChunk, PaperMetadata
from kdra.rl.environment import KDRAEnvironment
from kdra.rl.rollout.search_r1 import (
    KDRAEnvironmentRegistry,
    SearchR1KDRAAdapter,
    build_kdra_search_prompt,
    truncate_after_first_action,
)
from kdra.rl.tools.graph import GraphSearchTool
from kdra.rl.tools.vector import VectorSearchTool


ROOT = Path(__file__).resolve().parents[1]


def build_environment_factory(search_budget: int):
    metadata = PaperMetadata(
        paper_id="attention.txt", title="Attention Is All You Need"
    )
    chunk = PaperChunk(
        chunk_id="attention-summary",
        paper_id=metadata.paper_id,
        text=(ROOT / "data" / "attention.txt").read_text(encoding="utf-8")[:6000],
        section="paper",
        metadata=metadata,
    )
    retriever = DummyRetriever()
    retriever.index([chunk])
    graph = KnowledgeGraph.model_validate_json(
        (ROOT / "output" / "knowledge_graph.json").read_text(encoding="utf-8")
    )

    def factory() -> KDRAEnvironment:
        return KDRAEnvironment(
            vector_tool=VectorSearchTool(retriever),
            graph_tool=GraphSearchTool(graph),
            search_budget=search_budget,
        )

    return factory


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen3.5-0.8B")
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-turns", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--search-budget", type=int, default=3)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--protocol-stress", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--summary-only", action="store_true")
    args = parser.parse_args()
    if args.episodes < 1 or args.batch_size < 1 or args.max_turns < 1:
        raise ValueError("episodes, batch-size and max-turns must be positive")

    tokenizer = AutoTokenizer.from_pretrained(
        args.model, local_files_only=args.local_files_only
    )
    tokenizer.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=torch.bfloat16,
        local_files_only=args.local_files_only,
        low_cpu_mem_usage=False,
    ).to("cuda").eval()

    registry = KDRAEnvironmentRegistry(build_environment_factory(args.search_budget))
    adapter = SearchR1KDRAAdapter(registry)
    episode_ids = [f"qwen-{index:04d}" for index in range(args.episodes)]
    questions = []
    for index in range(args.episodes):
        if args.protocol_stress and index % 2 == 0:
            questions.append(
                "Before answering, first use vector_search to find what architecture "
                "Attention Is All You Need proposes and why."
            )
        elif args.protocol_stress:
            questions.append(
                "Before answering, first use graph_search for entity "
                "Synthetic_Data_Generation_Using_Large_Language_Models_Advances_in_Text_and_Code.pdf, "
                "then state one connected item."
            )
        else:
            questions.append(
                "What architecture does Attention Is All You Need propose, and why?"
            )
    messages = []
    for episode_id, question in zip(episode_ids, questions):
        registry.reset(episode_id, question)
        messages.append([{"role": "user", "content": build_kdra_search_prompt(question, args.search_budget)}])

    active = [True] * args.episodes
    traces: list[list[dict]] = [[] for _ in episode_ids]
    started = time.perf_counter()
    for _turn in range(args.max_turns):
        indices = [index for index, value in enumerate(active) if value]
        if not indices:
            break
        for offset in range(0, len(indices), args.batch_size):
            batch_indices = indices[offset:offset + args.batch_size]
            prompts = [
                tokenizer.apply_chat_template(
                    messages[index],
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
                for index in batch_indices
            ]
            inputs = tokenizer(prompts, return_tensors="pt", padding=True).to("cuda")
            with torch.no_grad():
                generated = model.generate(
                    **inputs,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=False,
                    pad_token_id=tokenizer.eos_token_id,
                    stop_strings=[
                        "</vector_search>",
                        "</graph_search>",
                        "</answer>",
                    ],
                    tokenizer=tokenizer,
                )
            texts = [
                truncate_after_first_action(tokenizer.decode(row[inputs.input_ids.shape[1]:], skip_special_tokens=True).strip())
                for row in generated
            ]
            batch_ids = [episode_ids[index] for index in batch_indices]
            outputs = adapter.execute_predictions(texts, batch_ids)
            for index, text, output in zip(batch_indices, texts, outputs):
                traces[index].append({
                    "action": text,
                    "valid": output.valid_action,
                    "action_name": output.action_name,
                    "observation": output.observation,
                    "done": output.done,
                })
                messages[index].append({"role": "assistant", "content": text})
                if output.observation:
                    messages[index].append({
                        "role": "user",
                        "content": output.observation
                        + "\nGenerate exactly one next action. If answering, use at most 40 words and close </answer>.",
                    })
                active[index] = not output.done

    report = {
        "model": args.model,
        "episodes": args.episodes,
        "completed": sum(not value for value in active),
        "unfinished": sum(active),
        "deadlock": False,
        "elapsed_seconds": round(time.perf_counter() - started, 3),
        "gpu_peak_mib": round(torch.cuda.max_memory_allocated() / 1024**2, 1),
        "statistics": adapter.statistics(),
        "traces": traces,
    }
    rendered = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    if args.summary_only:
        print(json.dumps({key: value for key, value in report.items() if key != "traces"}, ensure_ascii=False, indent=2))
    else:
        print(rendered)
    if report["unfinished"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
