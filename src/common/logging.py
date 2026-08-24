import json
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional


PROJECT_ROOT = Path(__file__).resolve().parents[2]
LOG_ROOT = PROJECT_ROOT / "data/agent_logs"


def agent_log_dir(agent: str) -> Path:
    safe_agent = "".join(
        character if character.isalnum() or character in "-_" else "_"
        for character in agent
    )
    return LOG_ROOT / safe_agent


def event_log_path(run_id: str, agent: str = "unknown") -> Path:
    return agent_log_dir(agent) / ".runs" / f"{run_id}.jsonl"


def run_log_path(agent: str) -> Path:
    return agent_log_dir(agent) / "runs.jsonl"


def reset_run_log(agent: str) -> None:
    """Start a fresh run log for one agent invocation."""
    target_path = run_log_path(agent)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    target_path.write_text("", encoding="utf-8")


def write_event(
    event: str,
    *,
    agent: str,
    run_id: str,
    log_path: Optional[Path] = None,
    **fields: Any,
) -> None:
    record: Dict[str, Any] = {
        "timestamp": datetime.now().astimezone().isoformat(timespec="milliseconds"),
        "event": event,
        "agent": agent,
        "run_id": run_id,
        **fields,
    }
    target_path = log_path or event_log_path(run_id, agent)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    with target_path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(record, ensure_ascii=False) + "\n")


def write_cli_event(event: str, **fields: Any) -> None:
    """Write one compact structured event to the CLI without polluting stdout."""
    record = {
        "timestamp": datetime.now().astimezone().isoformat(timespec="milliseconds"),
        "event": event,
        **fields,
    }
    print(json.dumps(record, ensure_ascii=False), file=sys.stderr, flush=True)


def token_usage(response: Any) -> Dict[str, Optional[int]]:
    """Normalize token usage from OpenAI and LangChain responses."""
    usage = getattr(response, "usage_metadata", None)
    if usage is None:
        usage = getattr(response, "usage", None)

    if usage is None:
        metadata = getattr(response, "response_metadata", {}) or {}
        usage = metadata.get("token_usage") or metadata.get("usage")

    def value(*names: str) -> Optional[int]:
        if usage is None:
            return None
        for name in names:
            if isinstance(usage, dict) and name in usage:
                return usage[name]
            candidate = getattr(usage, name, None)
            if candidate is not None:
                return candidate
        return None

    return {
        "input_tokens": value("input_tokens", "prompt_tokens"),
        "output_tokens": value("output_tokens", "completion_tokens"),
        "total_tokens": value("total_tokens"),
    }


def write_run_summary(
    *,
    agent: str,
    run_id: str,
    question: str,
    answer: Optional[str],
    started_at: float,
    status: str,
    question_id: Optional[str] = None,
    error: Optional[str] = None,
    summary_log_path: Optional[Path] = None,
) -> None:
    """Aggregate events for one run and append one summary record."""
    temporary_event_path = event_log_path(run_id, agent)
    events = []
    if temporary_event_path.exists():
        with temporary_event_path.open(encoding="utf-8") as file:
            for line in file:
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if event.get("run_id") == run_id:
                    events.append(event)

    search_events = [event for event in events if event.get("event") == "search"]
    tool_events = [event for event in events if event.get("event") == "tool_call"]
    llm_events = [event for event in events if event.get("event") == "llm_call"]

    def sum_tokens(name: str) -> Optional[int]:
        values = [event.get(name) for event in llm_events]
        values = [value for value in values if isinstance(value, int)]
        return sum(values) if values else None

    queries = [event.get("query") for event in search_events]
    source_chunk_ids = [
        source_id
        for event in search_events
        for source_id in event.get("result_chunk_ids", event.get("result_ids", []))
    ]
    source_document_ids = [
        source_id
        for event in search_events
        for source_id in event.get("result_document_ids", [])
    ]

    first_search = search_events[0] if search_events else {}
    embedding_model = first_search.get("embedding_model")
    embedding_dimensions = first_search.get("embedding_dimensions")
    embedding_input_tokens = [
        event.get("embedding_input_tokens")
        for event in search_events
        if isinstance(event.get("embedding_input_tokens"), int)
    ]

    searches = [
        {
            "query": event.get("query"),
            "top_k": event.get("top_k"),
            "collection": event.get("collection"),
            "index_dir": event.get("index_dir", event.get("chroma_path")),
            "embedding_model": event.get("embedding_model"),
            "embedding_dimensions": event.get("embedding_dimensions"),
            "embedding_input_tokens": event.get("embedding_input_tokens"),
            "result_count": event.get("result_count"),
            "result_chunk_ids": event.get(
                "result_chunk_ids", event.get("result_ids", [])
            ),
            "result_document_ids": event.get("result_document_ids", []),
            "unique_document_count": event.get("unique_document_count"),
            "results": event.get("results", []),
            "elapsed_ms": event.get("elapsed_ms"),
        }
        for event in search_events
    ]

    input_tokens = sum_tokens("input_tokens")
    output_tokens = sum_tokens("output_tokens")
    total_tokens = sum_tokens("total_tokens")
    if total_tokens is None and input_tokens is not None and output_tokens is not None:
        total_tokens = input_tokens + output_tokens

    summary = {
        "timestamp": datetime.now().astimezone().isoformat(timespec="milliseconds"),
        "record_type": "run",
        "run_id": run_id,
        "agent": agent,
        "status": status,
        "question_id": question_id,
        "question": question,
        "user_query": question,
        "answer": answer,
        "tool_calls": [
            {
                "tool_name": event.get("tool_name"),
                "tool_type": event.get("tool_type"),
                "query": event.get("query"),
            }
            for event in tool_events
        ],
        "retrieval": {
            "dataset": first_search.get("dataset"),
            "embedding_model": embedding_model,
            "embedding_dimensions": embedding_dimensions,
            "collection": first_search.get("collection"),
            "index_dir": first_search.get(
                "index_dir", first_search.get("chroma_path")
            ),
            "search_count": len(search_events),
            "search_queries": queries,
            "source_chunk_ids": source_chunk_ids,
            "source_document_ids": source_document_ids,
            "unique_document_count": len(set(source_document_ids)),
            "embedding_input_tokens": sum(embedding_input_tokens)
            if embedding_input_tokens
            else None,
            "searches": searches,
        },
        "llm": {
            "model": next(
                (event.get("model") for event in llm_events if event.get("model")),
                None,
            ),
            "call_count": len(llm_events),
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": total_tokens,
        },
        "elapsed_ms": round((time.perf_counter() - started_at) * 1000, 2),
        "error": error,
    }

    target_log_path = summary_log_path or run_log_path(agent)
    target_log_path.parent.mkdir(parents=True, exist_ok=True)
    with target_log_path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(summary, ensure_ascii=False) + "\n")

    write_cli_event(
        "run_summary",
        agent=agent,
        run_id=run_id,
        question_id=question_id,
        user_query=question,
        status=status,
        search_count=len(search_events),
        llm_input_tokens=input_tokens,
        llm_output_tokens=output_tokens,
        llm_total_tokens=total_tokens,
        elapsed_ms=summary["elapsed_ms"],
    )

    temporary_event_path.unlink(missing_ok=True)
