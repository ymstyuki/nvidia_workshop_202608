"""
Usage:
python -m src.indexing.build_multihop_rag_index
python -m src.indexing.build_multihop_rag_index --max-documents 10
"""

import argparse
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

import chromadb
import tiktoken
from dotenv import load_dotenv
from openai import OpenAI

from src.common.cli_logging import get_logger
from src.common.rag_config import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    COLLECTION_NAME,
    CORPUS_PATH,
    DATASET_ID,
    DATASET_REVISION,
    EMBEDDING_DIMENSIONS,
    EMBEDDING_MODEL,
    INDEX_DIR,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = CORPUS_PATH
DEFAULT_INDEX_DIR = INDEX_DIR
DEFAULT_COLLECTION = COLLECTION_NAME
DEFAULT_BATCH_SIZE = 100
logger = get_logger("build_multihop_rag_index")
load_dotenv(PROJECT_ROOT / ".env")


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def load_corpus(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise SystemExit(
            f"Corpus does not exist: {path}. "
            "Run download_multihop_rag_corpus first."
        )
    with path.open("r", encoding="utf-8") as file:
        records = json.load(file)
    if not isinstance(records, list) or not all(
        isinstance(record, dict) for record in records
    ):
        raise SystemExit(f"Expected a JSON array of objects: {path}")
    return records


def tokenizer_for_model():
    try:
        return tiktoken.encoding_for_model(EMBEDDING_MODEL)
    except KeyError:
        return tiktoken.get_encoding("cl100k_base")


def chunk_text(text: str, tokenizer) -> Iterator[tuple[int, str, int]]:
    token_ids = tokenizer.encode(text, disallowed_special=())
    if not token_ids:
        return
    step = CHUNK_SIZE - CHUNK_OVERLAP
    for chunk_index, start in enumerate(range(0, len(token_ids), step)):
        chunk_ids = token_ids[start : start + CHUNK_SIZE]
        if not chunk_ids:
            break
        chunk = tokenizer.decode(chunk_ids).strip()
        if chunk:
            yield chunk_index, chunk, len(chunk_ids)
        if start + CHUNK_SIZE >= len(token_ids):
            break


def stable_document_id(record: dict[str, Any]) -> str:
    identity = {
        "title": record.get("title", ""),
        "url": record.get("url", ""),
        "source": record.get("source", ""),
        "published_at": record.get("published_at", ""),
        "body": record.get("body", ""),
    }
    value = json.dumps(identity, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return f"doc_{hashlib.sha256(value).hexdigest()[:24]}"


def make_chunks(records: list[dict[str, Any]], tokenizer) -> Iterator[dict[str, Any]]:
    for document_index, record in enumerate(records):
        body = str(record.get("body", "")).strip()
        if not body:
            logger.warning("Skipping empty body document_index=%d", document_index)
            continue
        document_id = stable_document_id(record)
        for chunk_index, text, token_count in chunk_text(body, tokenizer):
            metadata = {
                "document_id": document_id,
                "document_index": document_index,
                "chunk_index": chunk_index,
                "title": str(record.get("title", "")),
                "source": str(record.get("source", "")),
                "published_at": str(record.get("published_at", "")),
                "url": str(record.get("url", "")),
                "author": str(record.get("author") or ""),
                "category": str(record.get("category", "")),
            }
            yield {
                "id": f"{document_id}_chunk_{chunk_index:05d}",
                "text": text,
                "tokens": token_count,
                "metadata": metadata,
            }


def embedding_client() -> OpenAI:
    try:
        return OpenAI(max_retries=3)
    except Exception as exc:
        raise SystemExit("OPENAI_API_KEY is not set") from exc


def embed_batch(client: OpenAI, texts: list[str]) -> tuple[list[list[float]], int]:
    response = client.embeddings.create(
        model=EMBEDDING_MODEL,
        input=texts,
        dimensions=EMBEDDING_DIMENSIONS,
        encoding_format="float",
    )
    ordered = sorted(response.data, key=lambda item: item.index)
    embeddings = [item.embedding for item in ordered]
    usage = getattr(response, "usage", None)
    total_tokens = int(getattr(usage, "total_tokens", 0) or 0)
    return embeddings, total_tokens


def open_collection(index_dir: Path, collection_name: str):
    index_dir.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(index_dir))
    collection = client.get_or_create_collection(
        name=collection_name,
        metadata={
            "hnsw:space": "cosine",
            "dataset": DATASET_ID,
            "dataset_revision": DATASET_REVISION,
            "embedding_model": EMBEDDING_MODEL,
            "embedding_dimensions": EMBEDDING_DIMENSIONS,
            "chunk_size": CHUNK_SIZE,
            "chunk_overlap": CHUNK_OVERLAP,
        },
    )
    metadata = collection.metadata or {}
    existing_model = metadata.get("embedding_model")
    existing_dimensions = metadata.get("embedding_dimensions")
    if existing_model and existing_model != EMBEDDING_MODEL:
        raise SystemExit(
            f"Collection embedding model mismatch: {existing_model} != {EMBEDDING_MODEL}"
        )
    if existing_dimensions and int(existing_dimensions) != EMBEDDING_DIMENSIONS:
        raise SystemExit(
            "Collection embedding dimensions mismatch: "
            f"{existing_dimensions} != {EMBEDDING_DIMENSIONS}"
        )
    return collection


def save_manifest(index_dir: Path, values: dict[str, Any]) -> None:
    path = index_dir / "manifest.json"
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8") as file:
        json.dump(values, file, ensure_ascii=False, indent=2)
        file.write("\n")
    temporary.replace(path)


def build_index(args: argparse.Namespace) -> None:
    if args.batch_size <= 0:
        raise SystemExit("batch-size must be greater than 0")
    records = load_corpus(args.input)
    if args.max_documents is not None:
        records = records[: args.max_documents]

    logger.info(
        "Starting input=%s documents=%d model=%s dimensions=%d "
        "chunk_size=%d chunk_overlap=%d batch_size=%d",
        args.input,
        len(records),
        EMBEDDING_MODEL,
        EMBEDDING_DIMENSIONS,
        CHUNK_SIZE,
        CHUNK_OVERLAP,
        args.batch_size,
    )
    tokenizer = tokenizer_for_model()
    collection = open_collection(args.index_dir, args.collection)
    client = embedding_client()
    started_at = time.perf_counter()
    chunks: list[dict[str, Any]] = []
    total_chunks = 0
    total_tokens = 0
    api_tokens = 0
    processed_documents = 0

    def flush() -> None:
        nonlocal total_chunks, total_tokens, api_tokens, processed_documents
        if not chunks:
            return
        texts = [item["text"] for item in chunks]
        embeddings, request_tokens = embed_batch(client, texts)
        if len(embeddings) != len(chunks):
            raise RuntimeError(
                f"Embedding count mismatch: expected={len(chunks)} actual={len(embeddings)}"
            )
        collection.upsert(
            ids=[item["id"] for item in chunks],
            documents=texts,
            embeddings=embeddings,
            metadatas=[item["metadata"] for item in chunks],
        )
        total_chunks += len(chunks)
        total_tokens += sum(item["tokens"] for item in chunks)
        api_tokens += request_tokens
        processed_documents = max(
            processed_documents,
            max(item["metadata"]["document_index"] for item in chunks) + 1,
        )
        elapsed = max(time.perf_counter() - started_at, 1e-9)
        logger.info(
            "Progress chunks=%d documents=%d/%d elapsed=%.1fs "
            "chunks_per_sec=%.1f local_tokens=%d api_tokens=%d",
            total_chunks,
            processed_documents,
            len(records),
            elapsed,
            total_chunks / elapsed,
            total_tokens,
            api_tokens,
        )
        chunks.clear()

    for item in make_chunks(records, tokenizer):
        chunks.append(item)
        if len(chunks) >= args.batch_size:
            flush()
    flush()

    elapsed = max(time.perf_counter() - started_at, 1e-9)
    manifest = {
        "created_at": now_iso(),
        "dataset": DATASET_ID,
        "dataset_revision": DATASET_REVISION,
        "input": str(args.input),
        "collection": args.collection,
        "index_dir": str(args.index_dir),
        "documents": len(records),
        "chunks": total_chunks,
        "local_tokens": total_tokens,
        "api_tokens": api_tokens,
        "embedding_model": EMBEDDING_MODEL,
        "embedding_dimensions": EMBEDDING_DIMENSIONS,
        "chunk_size": CHUNK_SIZE,
        "chunk_overlap": CHUNK_OVERLAP,
        "batch_size": args.batch_size,
        "elapsed_seconds": elapsed,
    }
    save_manifest(args.index_dir, manifest)
    logger.info(
        "Completed documents=%d chunks=%d collection_count=%d elapsed=%.1fs",
        len(records),
        total_chunks,
        collection.count(),
        elapsed,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build a Chroma index for the MultiHop-RAG corpus."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--index-dir", type=Path, default=DEFAULT_INDEX_DIR)
    parser.add_argument("--collection", default=DEFAULT_COLLECTION)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--max-documents", type=int)
    return parser.parse_args()


if __name__ == "__main__":
    build_index(parse_args())
