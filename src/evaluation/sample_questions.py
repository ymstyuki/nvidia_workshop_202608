"""
Usage:
python -m src.evaluation.sample_questions --per-type 10
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any

from src.common.rag_config import QUESTIONS_PATH


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT = PROJECT_ROOT / "data/evaluation/sample_questions.json"
DEFAULT_MANIFEST = PROJECT_ROOT / "data/evaluation/sample_manifest.json"
DEFAULT_SEED = 42
DEFAULT_PER_TYPE = 50


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create a stratified MultiHop-RAG evaluation question set."
    )
    parser.add_argument("--input", type=Path, default=QUESTIONS_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--per-type", type=int, default=DEFAULT_PER_TYPE)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.per_type <= 0:
        raise SystemExit("--per-type must be greater than 0")
    records = json.loads(args.input.read_text(encoding="utf-8"))
    if not isinstance(records, list):
        raise SystemExit("Input questions must be a JSON array")

    grouped: dict[str, list[tuple[int, dict[str, Any]]]] = {}
    for index, record in enumerate(records, start=1):
        if not isinstance(record, dict) or not record.get("question_type"):
            raise SystemExit(f"Invalid question record at index={index}")
        if record["question_type"] == "null_query":
            continue
        grouped.setdefault(str(record["question_type"]), []).append((index, record))

    rng = random.Random(args.seed)
    selected: list[tuple[int, dict[str, Any]]] = []
    for question_type in sorted(grouped):
        candidates = grouped[question_type]
        if len(candidates) < args.per_type:
            raise SystemExit(
                f"Not enough questions for {question_type}: "
                f"available={len(candidates)} requested={args.per_type}"
            )
        selected.extend(rng.sample(candidates, args.per_type))

    selected.sort(key=lambda item: item[0])
    output_records = []
    for original_index, record in selected:
        item = dict(record)
        item["question_id"] = f"q{original_index:03d}"
        output_records.append(item)

    counts = Counter(item["question_type"] for item in output_records)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(output_records, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    try:
        source_path = str(args.input.relative_to(PROJECT_ROOT))
    except ValueError:
        source_path = str(args.input)
    manifest = {
        "source": source_path,
        "seed": args.seed,
        "samples_per_type": args.per_type,
        "total": len(output_records),
        "question_types": dict(sorted(counts.items())),
        "question_ids": [item["question_id"] for item in output_records],
    }
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        f"Created {len(output_records)} questions at {args.output} "
        f"with seed={args.seed}: {dict(sorted(counts.items()))}"
    )


if __name__ == "__main__":
    main()
