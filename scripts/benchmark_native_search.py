"""Offline synthetic retrieval microbenchmark. Run with python -m scripts.benchmark_native_search.

Text uses in-memory SQLite FTS5. Embedding requires --mode embedding --asset-dir
PATH and times concurrent query/document encoding, then exact cosine retrieval
over the completed corpus. Neither mode measures a production storage backend.
Mixed timings include cold model startup and any overlapping calibration.
final_device, final_provider, threads and fallback_reason describe the status
at the end of encoding, not which devices served earlier batches.
"""

import argparse
import asyncio
import json
import math
import sqlite3
import sys
from contextlib import closing
from importlib import import_module
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
from numpy.typing import NDArray

TOPICS = (
    ("coolant", "Replace the cooling fluid when the engine overheats.", "coolant overheating"),
    ("invoice", "Reconcile overdue bills against the payment ledger.", "invoice billing"),
    ("shipment", "Trace missing parcels with the carrier tracking number.", "shipment delivery"),
    ("backup", "Recover deleted files using yesterday's snapshot.", "backup restore"),
)


def fixture(index: int) -> tuple[str, str]:
    site, topic = divmod(index, len(TOPICS))
    name, note, query = TOPICS[topic]
    if (site + topic) % 2:
        body = f'def {name}_site{site}():\n    """{note}"""\n    return schedule("{name}", {site})'
    else:
        body = f"# Site{site} maintenance\n\n## {name}\n{note}\nRecord the result in the site log."
    return body, f"site{site} {query}"


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("text", "embedding"), default="text")
    parser.add_argument("--asset-dir", type=Path)
    parser.add_argument("--size", type=int, default=10_000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--queries", type=int, default=100, help="At most one probe per document batch in embedding mode")
    args = parser.parse_args(argv)
    if not 1 <= args.size <= 100_000 or not 1 <= args.batch_size <= 128 or not 1 <= args.queries <= 256:
        parser.error("Expected size 1..100000, batch-size 1..128 and queries 1..256")
    if args.mode == "embedding" and (not args.asset_dir or not args.asset_dir.is_dir()):
        parser.error("embedding requires --asset-dir pointing to a local model pack")
    return args


def load_adapter(asset_dir: Path) -> Any:
    return import_module("ragtime.search.local").get_builtin_embeddings(asset_dir=asset_dir)


def percentiles(values: list[float]) -> dict[str, float]:
    ordered = sorted(values)
    return {f"p{p}": ordered[math.ceil(len(values) * p / 100) - 1] for p in (50, 95, 99)}


def peak_rss_bytes() -> int | None:
    if sys.platform not in {"linux", "darwin"}:
        return None
    import resource

    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1024 if sys.platform == "linux" else 1)


def quality(results: dict[int, list[int]]) -> dict[str, float]:
    ranks = [hits.index(target) + 1 for target, hits in results.items() if target in hits]
    return {
        "recall_at_1": ranks.count(1) / len(results),
        "recall_at_5": len(ranks) / len(results),
        "mrr_at_5": sum(1 / rank for rank in ranks) / len(results),
    }


def text_search(size: int, targets: list[int]) -> dict[str, Any]:
    with closing(sqlite3.connect(":memory:")) as db:
        db.execute("CREATE VIRTUAL TABLE corpus USING fts5(body)")
        start = perf_counter()
        db.executemany("INSERT INTO corpus(rowid, body) VALUES (?, ?)", ((i, fixture(i)[0]) for i in range(size)))
        db.commit()
        elapsed = perf_counter() - start
        results = {}
        timings = []
        for target in targets:
            site, topic, synonym = fixture(target)[1].split()
            start = perf_counter()
            rows = db.execute("SELECT rowid FROM corpus WHERE corpus MATCH ? ORDER BY rank, rowid LIMIT 5", (f"{site} AND ({topic} OR {synonym})",))
            results[target] = [row[0] for row in rows]
            timings.append((perf_counter() - start) * 1000)
    return {"documents_per_second": size / elapsed, "retrieval_ms": percentiles(timings), "quality": quality(results)}


def normalized(vectors: list[list[float]]) -> NDArray[np.float32]:
    matrix = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or (norms == 0).any():
        raise ValueError("Invalid embedding")
    return matrix / norms


async def embedding_search(args: argparse.Namespace, targets: list[int]) -> dict[str, Any]:
    adapter = load_adapter(args.asset_dir)
    batches = math.ceil(args.size / args.batch_size)
    probes = {i * batches // len(targets): target for i, target in enumerate(targets)}
    query_times = []
    batch_times = []
    queries = []

    async def encode_query(target: int) -> None:
        start = perf_counter()
        queries.append(await adapter.aembed_query(fixture(target)[1]))
        query_times.append((perf_counter() - start) * 1000)

    async def encode_batch(texts: list[str]) -> list[list[float]]:
        start = perf_counter()
        vectors = await adapter.aembed_documents(texts)
        batch_times.append((perf_counter() - start) * 1000)
        if len(vectors) != len(texts):
            raise ValueError("Document embedding count mismatch")
        return vectors

    try:
        start = perf_counter()
        corpus: NDArray[np.float32] | None = None
        for batch, offset in enumerate(range(0, args.size, args.batch_size)):
            end = min(offset + args.batch_size, args.size)
            texts = [fixture(i)[0] for i in range(offset, end)]
            if batch in probes:
                vectors, _ = await asyncio.gather(encode_batch(texts), encode_query(probes[batch]))
            else:
                vectors = await encode_batch(texts)
            if corpus is None:
                corpus = np.empty((args.size, len(vectors[0])), dtype=np.float32)
            corpus[offset:end] = normalized(vectors)
        assert corpus is not None
        elapsed = perf_counter() - start
        status = adapter.status()
        results = {}
        timings = []
        for target, query in zip(targets, normalized(queries), strict=True):
            start = perf_counter()
            results[target] = np.argsort(-(corpus @ query), kind="stable")[:5].tolist()
            timings.append((perf_counter() - start) * 1000)
        return {
            "final_device": status["device"],
            "final_provider": status["provider"],
            "threads": status.get("threads"),
            "fallback_reason": status.get("fallback_reason"),
            "queue_wait_total_ms": status["queue_wait_total_ms"],
            "last_queue_wait_ms": status["queue_wait_ms"],
            "scheduler_batches": status["batches"],
            "mixed_elapsed_seconds": elapsed,
            "documents_per_second": args.size / elapsed,
            "queries_per_second": len(targets) / elapsed,
            "batch_size": args.batch_size,
            "document_batch_ms": percentiles(batch_times),
            "query_embedding_ms": percentiles(query_times),
            "retrieval_ms": percentiles(timings),
            "quality": quality(results),
        }
    finally:
        await adapter.aclose()


async def run(args: argparse.Namespace) -> dict[str, Any]:
    embedding = args.mode == "embedding"
    count = min(args.queries, math.ceil(args.size / args.batch_size) if embedding else args.size)
    # Vary the offset so a stride divisible by the topic count still covers different topics.
    width = min(len(TOPICS), args.size // count)
    targets = [i * args.size // count + i % width for i in range(count)]
    metrics = await embedding_search(args, targets) if embedding else text_search(args.size, targets)
    return {
        "mode": args.mode,
        "documents": args.size,
        "queries": count,
        "peak_rss_bytes": peak_rss_bytes(),
        "final_device": None,
        "final_provider": None,
        "queue_wait_total_ms": None,
        **metrics,
    }


if __name__ == "__main__":
    print(json.dumps(asyncio.run(run(parse_args(sys.argv[1:]))), indent=2))
