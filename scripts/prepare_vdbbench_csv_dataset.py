#!/usr/bin/env python3
"""Convert headerless vector CSV files into a VDBBench dataset.

Each input line must contain one vector, for example ``0.1,0.2,0.3`` or
``[0.1,0.2,0.3]``. Input files are read incrementally and are never loaded
into memory as a whole.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections.abc import Iterable, Iterator
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "input_root",
        type=Path,
        help="Directory containing the raw headerless CSV files",
    )
    parser.add_argument(
        "output_dir",
        type=Path,
        help="VDBench custom dataset output directory",
    )
    parser.add_argument(
        "--query-count",
        type=int,
        default=5000,
        help="Number of final vectors reserved for test.parquet (default: 5000)",
    )
    parser.add_argument(
        "--train-rows-per-file",
        type=int,
        default=0,
        help="Rows per train Parquet file; ignored when --train-file-count is set",
    )
    parser.add_argument(
        "--train-file-count",
        type=int,
        default=0,
        help="Exact number of train Parquet files; takes precedence over rows per file",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=10_000,
        help="Rows held in memory per conversion batch (default: 10000)",
    )
    parser.add_argument(
        "--pattern",
        default="*.csv",
        help="Input filename pattern, recursively applied (default: *.csv)",
    )
    parser.add_argument(
        "--allow-non-finite",
        action="store_true",
        help="Allow NaN or infinity values; disabled by default",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Only discover files and infer dimensions; do not write output",
    )
    return parser.parse_args()


def discover_input_files(input_root: Path, pattern: str) -> list[Path]:
    if input_root.is_file():
        return [input_root]
    if not input_root.is_dir():
        raise ValueError(f"Input path does not exist or is not a directory: {input_root}")
    files = sorted(path for path in input_root.rglob(pattern) if path.is_file())
    if not files:
        raise ValueError(f"No files matching {pattern!r} found below {input_root}")
    return files


def parse_vector_line(line: str, line_number: int, path: Path, allow_non_finite: bool) -> list[float]:
    stripped_line = line.strip()
    if not stripped_line:
        raise ValueError(f"Empty line at {path}:{line_number}")
    if stripped_line.startswith("[") and stripped_line.endswith("]"):
        stripped_line = stripped_line[1:-1]
    values = next(csv.reader([stripped_line], skipinitialspace=True))
    try:
        vector = [float(value.strip()) for value in values]
    except ValueError as error:
        raise ValueError(f"Non-numeric value at {path}:{line_number}") from error
    if not vector:
        raise ValueError(f"Empty vector at {path}:{line_number}")
    if not allow_non_finite and not all(math.isfinite(value) for value in vector):
        raise ValueError(f"Non-finite vector value at {path}:{line_number}")
    return vector


def iter_vectors(
    input_files: Iterable[Path],
    dimension: int | None,
    allow_non_finite: bool,
) -> Iterator[tuple[int, list[float]]]:
    global_id = 0
    expected_dimension = dimension
    for path in input_files:
        with path.open("r", encoding="utf-8", errors="strict", newline="") as input_file:
            for line_number, line in enumerate(input_file, start=1):
                vector = parse_vector_line(line, line_number, path, allow_non_finite)
                if expected_dimension is None:
                    expected_dimension = len(vector)
                if len(vector) != expected_dimension:
                    raise ValueError(
                        f"Dimension mismatch at {path}:{line_number}: "
                        f"expected {expected_dimension}, got {len(vector)}"
                    )
                yield global_id, vector
                global_id += 1


def make_arrow_table(rows: list[tuple[int, list[float]]]) -> pa.Table:
    identifiers = [row[0] for row in rows]
    vectors = pa.array([row[1] for row in rows], type=pa.list_(pa.float32()))
    return pa.table({"id": pa.array(identifiers, type=pa.int64()), "emb": vectors})


def write_dataset(
    input_files: list[Path],
    output_dir: Path,
    query_count: int,
    train_rows_per_file: int,
    train_file_count: int,
    batch_size: int,
    allow_non_finite: bool,
) -> dict[str, object]:
    if query_count <= 0:
        raise ValueError("--query-count must be positive")
    if train_file_count < 0 or train_rows_per_file < 0 or batch_size <= 0:
        raise ValueError("file and batch sizing options cannot be negative")
    if train_file_count == 0 and train_rows_per_file == 0:
        raise ValueError("set either --train-file-count or --train-rows-per-file")

    total_rows = 0
    dimension: int | None = None
    for global_id, vector in iter_vectors(input_files, None, allow_non_finite):
        del global_id
        total_rows += 1
        dimension = dimension or len(vector)
    if total_rows <= query_count:
        raise ValueError(f"Input contains only {total_rows} rows; it must contain more than query_count={query_count}")

    train_total_rows = total_rows - query_count
    if train_file_count:
        if train_file_count > train_total_rows:
            raise ValueError(f"--train-file-count={train_file_count} exceeds train rows={train_total_rows}")
        base_rows, extra_rows = divmod(train_total_rows, train_file_count)
        target_rows = [base_rows + (index < extra_rows) for index in range(train_file_count)]
    else:
        target_rows = []

    output_dir.mkdir(parents=True, exist_ok=True)
    staging_dir = output_dir / ".staging"
    staging_dir.mkdir(exist_ok=True)
    for old_path in output_dir.glob("train-*.parquet"):
        old_path.unlink()
    train_paths = [staging_dir / f"train-{index:03d}.parquet" for index in range(len(target_rows))]
    if not target_rows:
        train_paths = []
    train_writers: dict[int, pq.ParquetWriter] = {}
    query_rows: list[tuple[int, list[float]]] = []
    current_file_rows: list[tuple[int, list[float]]] = []
    current_file_index = 0
    current_file_target = target_rows[0] if target_rows else train_rows_per_file
    current_train_rows = 0
    second_pass_id = 0

    def flush_batch() -> None:
        if not current_file_rows:
            return
        train_path = (
            staging_dir / f"train-{current_file_index:03d}.parquet"
            if not target_rows
            else train_paths[current_file_index]
        )
        writer = train_writers.get(current_file_index)
        if writer is None:
            writer = pq.ParquetWriter(
                train_path,
                make_arrow_table(current_file_rows).schema,
                compression="zstd",
            )
            train_writers[current_file_index] = writer
            if not target_rows:
                train_paths.append(train_path)
        writer.write_table(make_arrow_table(current_file_rows))
        current_file_rows.clear()

    for global_id, vector in iter_vectors(input_files, dimension, allow_non_finite):
        second_pass_id += 1
        if global_id >= train_total_rows:
            query_rows.append((global_id, vector))
            continue
        current_file_rows.append((global_id, vector))
        current_train_rows += 1
        if len(current_file_rows) >= batch_size or current_train_rows >= current_file_target:
            flush_batch()
        if current_train_rows >= current_file_target:
            current_file_index += 1
            current_train_rows = 0
            if target_rows and current_file_index < len(target_rows):
                current_file_target = target_rows[current_file_index]
        if second_pass_id % batch_size == 0:
            print(f"read_rows={second_pass_id}", flush=True)
    flush_batch()
    for writer in train_writers.values():
        writer.close()

    test_path = staging_dir / "test.parquet"
    pq.write_table(make_arrow_table(query_rows), test_path, compression="zstd")
    for staged_path in train_paths:
        staged_path.replace(output_dir / staged_path.name)
    test_path.replace(output_dir / "test.parquet")
    staging_dir.rmdir()

    metadata = {
        "input_files": [str(path) for path in input_files],
        "total_input_rows": total_rows,
        "train_rows": train_total_rows,
        "test_rows": query_count,
        "dimension": dimension,
        "metric_type": "COSINE",
        "train_file_count": len(train_paths),
        "requested_train_file_count": train_file_count or None,
        "requested_train_rows_per_file": train_rows_per_file or None,
        "train_file_pattern": "train-*.parquet",
        "query_policy": "last query_count input rows reserved as independent test rows",
        "ground_truth_status": "not generated",
    }
    (output_dir / "conversion_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return metadata


def main() -> int:
    arguments = parse_arguments()
    input_files = discover_input_files(arguments.input_root, arguments.pattern)
    print("discovered_files:")
    for path in input_files:
        print(f"  {path}")

    first_vector = next(iter_vectors(input_files, None, arguments.allow_non_finite), None)
    if first_vector is None:
        raise ValueError("Input files contain no vectors")
    print(f"inferred_dimension={len(first_vector[1])}")

    if arguments.dry_run:
        print("dry_run=true")
        return 0

    metadata = write_dataset(
        input_files=input_files,
        output_dir=arguments.output_dir,
        query_count=arguments.query_count,
        train_rows_per_file=arguments.train_rows_per_file,
        train_file_count=arguments.train_file_count,
        batch_size=arguments.batch_size,
        allow_non_finite=arguments.allow_non_finite,
    )
    print(json.dumps(metadata, ensure_ascii=False, indent=2))
    print(f"dataset_written={arguments.output_dir}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(1) from error
