#!/usr/bin/env python3
"""Generate a sharded random VDBBench dataset with exact cosine ground truth."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
from pyarrow import parquet


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--base-count", type=int, default=1_000_000)
    parser.add_argument("--dimension", type=int, default=768)
    parser.add_argument("--query-count", type=int, default=1_000)
    parser.add_argument("--rows-per-file", type=int, default=100_000)
    parser.add_argument("--ground-truth-k", type=int, default=100)
    parser.add_argument("--query-batch-size", type=int, default=32)
    parser.add_argument("--base-batch-size", type=int, default=100_000)
    parser.add_argument("--seed", type=int, default=20260903)
    return parser.parse_args()


def write_vectors(path: Path, identifiers: np.ndarray, vectors: np.ndarray) -> None:
    table = pa.table(
        {
            "id": pa.array(identifiers, type=pa.int64()),
            "emb": pa.array(vectors.tolist(), type=pa.list_(pa.float32())),
        }
    )
    parquet.write_table(table, path, compression="zstd")


def normalize_vectors(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.maximum(norms, np.finfo(np.float32).eps)


def generate_ground_truth(
    base_vectors: np.ndarray,
    base_ids: np.ndarray,
    query_vectors: np.ndarray,
    top_k: int,
    query_batch_size: int,
    base_batch_size: int,
) -> list[list[int]]:
    normalized_queries = normalize_vectors(query_vectors)
    best_scores = np.full((len(query_vectors), top_k), -np.inf, dtype=np.float32)
    best_ids = np.full((len(query_vectors), top_k), -1, dtype=np.int64)

    for query_start in range(0, len(query_vectors), query_batch_size):
        query_end = min(query_start + query_batch_size, len(query_vectors))
        query_block = normalized_queries[query_start:query_end]
        local_scores = best_scores[query_start:query_end]
        local_ids = best_ids[query_start:query_end]
        for base_start in range(0, len(base_vectors), base_batch_size):
            base_end = min(base_start + base_batch_size, len(base_vectors))
            normalized_base = normalize_vectors(base_vectors[base_start:base_end])
            scores = query_block @ normalized_base.T
            candidate_scores = np.concatenate((local_scores, scores), axis=1)
            candidate_ids = np.concatenate(
                (local_ids, np.broadcast_to(base_ids[base_start:base_end], scores.shape)),
                axis=1,
            )
            selected = np.argpartition(candidate_scores, -top_k, axis=1)[:, -top_k:]
            row_indices = np.arange(len(query_block))[:, None]
            local_scores = candidate_scores[row_indices, selected]
            local_ids = candidate_ids[row_indices, selected]
            order = np.argsort(-local_scores, axis=1)
            local_scores = np.take_along_axis(local_scores, order, axis=1)
            local_ids = np.take_along_axis(local_ids, order, axis=1)
        best_scores[query_start:query_end] = local_scores
        best_ids[query_start:query_end] = local_ids
        print(f"ground_truth_queries={query_end}", flush=True)

    return best_ids.tolist()


def main() -> int:
    arguments = parse_arguments()
    if arguments.base_count <= arguments.query_count:
        raise ValueError("base-count must be greater than query-count")
    if arguments.ground_truth_k <= 0 or arguments.ground_truth_k > arguments.base_count:
        raise ValueError("ground-truth-k must be between 1 and base-count")

    output_dir = arguments.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(arguments.seed)
    base_vectors = rng.standard_normal((arguments.base_count, arguments.dimension), dtype=np.float32)
    query_vectors = rng.standard_normal((arguments.query_count, arguments.dimension), dtype=np.float32)
    base_ids = np.arange(arguments.base_count, dtype=np.int64)
    query_ids = np.arange(arguments.base_count, arguments.base_count + arguments.query_count, dtype=np.int64)

    train_count = 0
    train_file_count = 0
    for start in range(0, arguments.base_count, arguments.rows_per_file):
        end = min(start + arguments.rows_per_file, arguments.base_count)
        write_vectors(
            output_dir / f"train-{train_file_count:03d}.parquet", base_ids[start:end], base_vectors[start:end]
        )
        train_count += end - start
        train_file_count += 1
        print(f"wrote_train_file={train_file_count} rows={end - start}", flush=True)

    write_vectors(output_dir / "test.parquet", query_ids, query_vectors)
    neighbors = generate_ground_truth(
        base_vectors=base_vectors,
        base_ids=base_ids,
        query_vectors=query_vectors,
        top_k=arguments.ground_truth_k,
        query_batch_size=arguments.query_batch_size,
        base_batch_size=arguments.base_batch_size,
    )
    parquet.write_table(
        pa.table(
            {
                "id": pa.array(query_ids, type=pa.int64()),
                "neighbors_id": pa.array(neighbors, type=pa.list_(pa.int64())),
            }
        ),
        output_dir / "neighbors.parquet",
        compression="zstd",
    )
    metadata = {
        "base_count": train_count,
        "query_count": arguments.query_count,
        "dimension": arguments.dimension,
        "metric_type": "COSINE",
        "train_file_count": train_file_count,
        "rows_per_file": arguments.rows_per_file,
        "ground_truth_k": arguments.ground_truth_k,
        "seed": arguments.seed,
        "query_policy": "independent random queries generated from a separate RNG stream",
        "ground_truth_policy": "exact cosine via normalized dot product, blockwise exhaustive scan",
    }
    (output_dir / "dataset_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(metadata, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
