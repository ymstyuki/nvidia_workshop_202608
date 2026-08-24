"""
Usage:
python -m src.ingestion.download_multihop_rag_questions
"""

import argparse
import hashlib
import json
import time
from collections import Counter
from pathlib import Path
from urllib.request import Request, urlopen

from src.common.cli_logging import get_logger


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data/raw/multihop_rag"
DATASET_ID = "yixuantt/MultiHopRAG"
DATASET_REVISION = "e37cfddd4286ea6c5723f159cff03289381548e4"
DATASET_FILE = "MultiHopRAG.json"
DATASET_URL = (
    f"https://huggingface.co/datasets/{DATASET_ID}/resolve/"
    f"{DATASET_REVISION}/{DATASET_FILE}?download=true"
)
CHUNK_SIZE = 1024 * 1024
REPORT_INTERVAL_SECONDS = 5
logger = get_logger("download_multihop_rag_questions")


def format_bytes(value: float) -> str:
    units = ("B", "KiB", "MiB", "GiB")
    for unit in units:
        if abs(value) < 1024 or unit == units[-1]:
            return f"{value:.1f} {unit}"
        value /= 1024
    return f"{value:.1f} GiB"


def load_json(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as file:
        data = json.load(file)
    if not isinstance(data, list) or not all(isinstance(item, dict) for item in data):
        raise ValueError(f"Expected a JSON array of objects: {path}")
    return data


def validate_questions(records: list[dict]) -> Counter[str]:
    required_fields = ("query", "answer", "question_type", "evidence_list")
    question_types: Counter[str] = Counter()
    for index, record in enumerate(records):
        missing = [field for field in required_fields if field not in record]
        if missing:
            raise ValueError(
                f"Question record {index} is missing required fields: {missing}"
            )
        if not record["query"]:
            raise ValueError(f"Question record {index} has an empty query")
        if not isinstance(record["evidence_list"], list):
            raise ValueError(f"Question record {index} has an invalid evidence_list")
        question_types[str(record["question_type"])] += 1
    return question_types


def download(output_path: Path) -> int:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if output_path.exists():
        try:
            records = load_json(output_path)
            question_types = validate_questions(records)
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            logger.warning("Existing questions are invalid; downloading again: %s", exc)
        else:
            logger.info(
                "Already downloaded path=%s records=%d question_types=%s",
                output_path,
                len(records),
                dict(question_types),
            )
            return len(records)

    partial_path = output_path.with_suffix(output_path.suffix + ".part")
    request = Request(DATASET_URL, headers={"User-Agent": "nsamp-multihop-rag/1.0"})
    started_at = time.perf_counter()
    downloaded = 0
    digest = hashlib.sha256()
    logger.info(
        "Downloading dataset=%s revision=%s file=%s",
        DATASET_ID,
        DATASET_REVISION,
        DATASET_FILE,
    )

    with urlopen(request, timeout=120) as response, partial_path.open("wb") as output:
        total = int(response.headers.get("Content-Length", 0))
        last_report_at = started_at - REPORT_INTERVAL_SECONDS
        while True:
            chunk = response.read(CHUNK_SIZE)
            if not chunk:
                break
            output.write(chunk)
            digest.update(chunk)
            downloaded += len(chunk)

            now = time.perf_counter()
            if now - last_report_at < REPORT_INTERVAL_SECONDS and not (
                total and downloaded >= total
            ):
                continue
            elapsed = max(now - started_at, 1e-9)
            speed = downloaded / elapsed
            if total:
                percent = downloaded / total * 100
                eta = (total - downloaded) / speed if speed else 0
                logger.info(
                    "progress=%.2f%% downloaded=%s/%s speed=%s/s eta=%ss",
                    percent,
                    format_bytes(downloaded),
                    format_bytes(total),
                    format_bytes(speed),
                    f"{eta:.0f}",
                )
            else:
                logger.info(
                    "downloaded=%s speed=%s/s",
                    format_bytes(downloaded),
                    format_bytes(speed),
                )
            last_report_at = now

    try:
        records = load_json(partial_path)
        question_types = validate_questions(records)
    except (OSError, json.JSONDecodeError, ValueError):
        partial_path.unlink(missing_ok=True)
        raise

    partial_path.replace(output_path)
    logger.info(
        "Saved path=%s records=%d question_types=%s sha256=%s",
        output_path,
        len(records),
        dict(question_types),
        digest.hexdigest(),
    )
    return len(records)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download the official MultiHop-RAG question dataset."
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    try:
        download(args.output_dir / DATASET_FILE)
    except KeyboardInterrupt:
        logger.warning("Interrupted")
        raise SystemExit(130) from None


if __name__ == "__main__":
    main()
