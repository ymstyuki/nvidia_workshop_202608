"""
Usage:
python -m src.retrieval.chroma_search "Who is the individual associated with the cryptocurrency industry?"
"""

import argparse
import json
import os
import time
import uuid
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from src.common.logging import event_log_path, write_cli_event, write_event
from src.common.rag_config import (
    COLLECTION_NAME,
    DATASET_ID,
    EMBEDDING_DIMENSIONS,
    EMBEDDING_MODEL,
    INDEX_DIR,
    DEFAULT_TOP_K,
    DEFAULT_MAX_SEARCHES,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")


def openai_client():
    try:
        from openai import OpenAI
    except ImportError as exc:
        raise RuntimeError("openai is not installed") from exc

    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY is not set")
    return OpenAI(max_retries=3)


def embedding_texts(
    client,
    texts: list[str],
) -> tuple[list[list[float]], int | None]:
    try:
        response = client.embeddings.create(
            model=EMBEDDING_MODEL,
            input=texts,
            dimensions=EMBEDDING_DIMENSIONS,
            encoding_format="float",
        )
    except Exception as exc:
        raise RuntimeError(f"embedding failed: {exc}") from exc

    ordered = sorted(response.data, key=lambda item: item.index)
    usage = getattr(response, "usage", None)
    total_tokens = getattr(usage, "total_tokens", None)
    if total_tokens is not None:
        total_tokens = int(total_tokens)
    return [item.embedding for item in ordered], total_tokens


def chroma_client(index_dir: Path):
    try:
        import chromadb
    except ImportError as exc:
        raise RuntimeError(
            "Missing dependency: run `pip install -r requirements.txt`."
        ) from exc

    if not index_dir.exists():
        raise ValueError(
            f"Chroma index not found: {index_dir}. "
            "Run build_multihop_rag_index first."
        )
    return chromadb.PersistentClient(path=str(index_dir))


def get_collection(index_dir: Path, collection_name: str):
    journal_path = index_dir / "chroma.sqlite3-journal"
    if journal_path.exists():
        raise ValueError(
            "Chroma index is currently being written. "
            "Wait for the index build to finish before searching."
        )

    db = chroma_client(index_dir)
    try:
        collection = db.get_collection(name=collection_name)
    except Exception as exc:
        raise ValueError(
            f"Chroma collection not found: {collection_name}. "
            "Run build_multihop_rag_index first."
        ) from exc

    metadata = collection.metadata or {}
    if metadata.get("embedding_model") not in (None, EMBEDDING_MODEL):
        raise ValueError(
            "Chroma collection embedding model does not match the shared config."
        )
    dimensions = metadata.get("embedding_dimensions")
    if dimensions is not None and int(dimensions) != EMBEDDING_DIMENSIONS:
        raise ValueError(
            "Chroma collection embedding dimensions do not match the shared config."
        )
    return collection


def search(
    query: str,
    top_k: int = DEFAULT_TOP_K,
    chroma_path: Path = INDEX_DIR,
    collection_name: str = COLLECTION_NAME,
    agent: str | None = None,
    run_id: str | None = None,
    log_path: Path | None = None,
) -> list[dict[str, Any]]:
    """Search the MultiHop-RAG corpus and return ranked chunks.

    The returned records retain both chunk-level and source-article-level IDs.
    One structured search event is written to the shared JSONL log.
    """
    if not query.strip():
        raise ValueError("query must not be empty")
    if top_k <= 0:
        raise ValueError("top_k must be greater than 0")

    started_at = time.perf_counter()
    agent = agent or os.getenv("RAG_AGENT", "unknown")
    run_id = run_id or os.getenv("RAG_RUN_ID") or str(uuid.uuid4())
    if agent in {"langgraph-tool", "hermes-skill"} and top_k != DEFAULT_TOP_K:
        raise ValueError(
            f"Agent evaluation searches must use top_k={DEFAULT_TOP_K}."
        )
    event_path = log_path or event_log_path(run_id, agent)
    search_events = 0
    if event_path.exists():
        with event_path.open(encoding="utf-8") as file:
            for line in file:
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if event.get("event") == "search" and event.get("run_id") == run_id:
                    search_events += 1
    if search_events >= DEFAULT_MAX_SEARCHES:
        raise ValueError(
            f"Maximum search count ({DEFAULT_MAX_SEARCHES}) reached for run_id={run_id}."
        )
    tool_type = {
        "langgraph-tool": "langgraph_tool",
        "hermes-skill": "hermes_skill",
    }.get(agent, "cli")
    write_event(
        "tool_call",
        agent=agent,
        run_id=run_id,
        log_path=log_path,
        tool_name="chroma_search",
        tool_type=tool_type,
        query=query,
    )
    write_cli_event(
        "tool_call",
        agent=agent,
        run_id=run_id,
        tool_name="chroma_search",
        tool_type=tool_type,
        query=query,
    )
    collection = get_collection(chroma_path, collection_name)

    try:
        collection_count = collection.count()
    except Exception as exc:
        raise ValueError(
            "Chroma index is not ready. Ensure the index build has finished."
        ) from exc
    if collection_count == 0:
        raise ValueError("Chroma collection is empty. Run build_multihop_rag_index first.")

    client = openai_client()
    query_embedding, embedding_input_tokens = embedding_texts(client, [query])

    try:
        results = collection.query(
            query_embeddings=[query_embedding[0]],
            n_results=min(top_k, collection_count),
            include=["documents", "metadatas", "distances"],
        )
    except Exception as exc:
        raise ValueError(
            "Chroma search failed. Ensure the index is not being written."
        ) from exc

    structured_results = []
    for rank, (result_id, document, metadata, distance) in enumerate(
        zip(
            results["ids"][0],
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        ),
        start=1,
    ):
        metadata = metadata or {}
        structured_results.append(
            {
                "id": result_id,
                "chunk_id": result_id,
                "document_id": metadata.get("document_id", result_id),
                "document": document,
                "metadata": metadata,
                "distance": distance,
                "rank": rank,
            }
        )

    document_ids = [result["document_id"] for result in structured_results]
    write_event(
        "search",
        agent=agent,
        run_id=run_id,
        log_path=log_path,
        dataset=DATASET_ID,
        query=query,
        top_k=top_k,
        collection=collection_name,
        index_dir=str(chroma_path),
        embedding_model=EMBEDDING_MODEL,
        embedding_dimensions=EMBEDDING_DIMENSIONS,
        embedding_input_tokens=embedding_input_tokens,
        result_count=len(structured_results),
        result_ids=[result["chunk_id"] for result in structured_results],
        result_chunk_ids=[result["chunk_id"] for result in structured_results],
        result_document_ids=document_ids,
        unique_document_count=len(set(document_ids)),
        distances=[result["distance"] for result in structured_results],
        results=structured_results,
        elapsed_ms=round((time.perf_counter() - started_at) * 1000, 2),
    )
    write_cli_event(
        "search",
        agent=agent,
        run_id=run_id,
        query=query,
        top_k=top_k,
        result_count=len(structured_results),
        result_chunk_ids=[result["chunk_id"] for result in structured_results],
        embedding_input_tokens=embedding_input_tokens,
        elapsed_ms=round((time.perf_counter() - started_at) * 1000, 2),
    )
    return structured_results


def search_index(args: argparse.Namespace) -> None:
    try:
        results = search(
            query=args.query,
            top_k=args.top_k,
            chroma_path=args.index_dir,
            collection_name=args.collection,
            agent=args.agent,
            run_id=args.run_id,
        )
    except (ValueError, RuntimeError) as exc:
        raise SystemExit(str(exc)) from exc
    print(json.dumps(results, ensure_ascii=False, indent=2))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Search the MultiHop-RAG Chroma index."
    )
    parser.add_argument("query")
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    parser.add_argument("--agent", default=os.getenv("RAG_AGENT", "cli"))
    parser.add_argument("--run-id", default=os.getenv("RAG_RUN_ID"))
    parser.add_argument("--index-dir", type=Path, default=INDEX_DIR)
    parser.add_argument("--collection", default=COLLECTION_NAME)
    return parser.parse_args()


def main() -> None:
    search_index(parse_args())


if __name__ == "__main__":
    main()
