"""Deterministic Phase 0 baseline for KDRA ingestion and retrieval.

This script intentionally avoids external LLM APIs. It records the current
behavior that Phase 1 adapters must preserve.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from kdra.core.kg import GraphBuilder
from kdra.core.reasoning.dummy import DummyExtractor
from kdra.core.reasoning.engine import MockReasoningEngine
from kdra.core.reasoning.qa import ResearchAssistant
from kdra.core.retrieval.vector import VectorRetriever
from kdra.core.schemas import PaperMetadata
from kdra.core.ingestion import PaperIngestor


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data" / "attention.txt"


def elapsed_ms(start: float) -> float:
    return round((time.perf_counter() - start) * 1000, 3)


def fresh_vector_probe() -> int:
    """Probe the vector index from a fresh process before any index call."""
    retriever = VectorRetriever()
    result = {
        "fresh_process_result_count": len(retriever.retrieve("attention", top_k=1)),
        "persistent_index_available": bool(retriever.chunks and retriever.embeddings is not None),
    }
    print(json.dumps(result))
    return 0


def run_baseline() -> dict:
    timings = {}
    metadata = PaperMetadata(
        paper_id="attention.txt",
        title="Attention baseline",
        authors=[],
    )

    start = time.perf_counter()
    chunks = PaperIngestor().ingest_file(str(SOURCE), metadata)
    timings["ingest_ms"] = elapsed_ms(start)
    assert chunks, "ingestion returned no chunks"

    start = time.perf_counter()
    extraction = DummyExtractor().extract(metadata.paper_id, chunks)
    extraction.metadata = metadata
    timings["dummy_extract_ms"] = elapsed_ms(start)

    start = time.perf_counter()
    graph = GraphBuilder().build_subgraph(extraction)
    timings["graph_build_ms"] = elapsed_ms(start)
    assert graph.nodes and graph.edges, "graph construction returned an empty graph"

    start = time.perf_counter()
    retriever = VectorRetriever()
    retriever.index(chunks)
    vector_results = retriever.retrieve("attention mechanism sequence modeling", top_k=3)
    timings["vector_index_and_query_ms"] = elapsed_ms(start)
    assert vector_results, "vector retrieval returned no evidence"

    assistant = ResearchAssistant(engine=MockReasoningEngine(), retriever=retriever)
    assistant.kg = graph
    start = time.perf_counter()
    graph_observation = assistant._search_kg("attention.txt")
    timings["graph_query_ms"] = elapsed_ms(start)
    assert "KG Connections" in graph_observation, graph_observation

    env = os.environ.copy()
    env["HF_HUB_OFFLINE"] = "1"
    probe = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), "--fresh-vector-probe"],
        cwd=ROOT,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    fresh_state = json.loads(probe.stdout.strip().splitlines()[-1])

    graph_lines = graph_observation.splitlines()
    normalized_graph_observation = "\n".join(
        graph_lines[:1] + sorted(graph_lines[1:])
    )
    chunk_fingerprints = [
        hashlib.sha256(chunk.text.encode("utf-8")).hexdigest()[:16]
        for chunk, _ in vector_results
    ]

    return {
        "source": str(SOURCE.relative_to(ROOT)),
        "paper_count": 1,
        "chunk_count": len(chunks),
        "node_count": len(graph.nodes),
        "edge_count": len(graph.edges),
        # Chunk IDs are UUIDs in the current chunker, so stable text hashes are
        # used for reproducible ranking records.
        "vector_top_fingerprints": chunk_fingerprints,
        "vector_top_scores": [round(score, 6) for _, score in vector_results],
        "vector_model_device": str(retriever.model.device),
        "graph_observation": normalized_graph_observation,
        "fresh_process_vector_state": fresh_state,
        "timings": timings,
        "temporary_output_only": True,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fresh-vector-probe", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    if args.fresh_vector_probe:
        return fresh_vector_probe()

    result = run_baseline()
    rendered = json.dumps(result, ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
