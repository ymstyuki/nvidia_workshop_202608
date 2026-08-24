"""
Usage:
python -m src.evaluation.evaluate
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import statistics
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit, urlunsplit

from dotenv import load_dotenv

from src.common.rag_config import (
    DEFAULT_MAX_SEARCHES,
    EMBEDDING_MODEL,
    QUESTIONS_PATH,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data/evaluation"
DEFAULT_LOGS = {
    "langgraph-tool": PROJECT_ROOT / "data/agent_logs/langgraph-tool/runs.jsonl",
    "hermes-skill": PROJECT_ROOT / "data/agent_logs/hermes-skill/runs.jsonl",
}
RAGAS_LLM_MODEL = "gpt-5.6-luna"
load_dotenv(PROJECT_ROOT / ".env")


def load_json(path: Path) -> Any:
    with path.open(encoding="utf-8") as file:
        return json.load(file)


def load_runs(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    with path.open(encoding="utf-8") as file:
        for line in file:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if row.get("record_type") == "run":
                rows.append(row)
    return rows


def normalize_url(value: Any) -> str:
    if not isinstance(value, str) or not value:
        return ""
    parsed = urlsplit(value.strip())
    path = parsed.path.rstrip("/")
    return urlunsplit((parsed.scheme.lower(), parsed.netloc.lower(), path, "", ""))


def article_key(value: dict[str, Any]) -> str:
    metadata = value.get("metadata", value)
    url = normalize_url(metadata.get("url"))
    if url:
        return f"url:{url}"
    title = str(metadata.get("title", "")).strip().casefold()
    source = str(metadata.get("source", "")).strip().casefold()
    if title or source:
        return f"article:{title}|{source}"
    return str(metadata.get("document_id") or metadata.get("id") or "")


def gold_keys(record: dict[str, Any]) -> set[str]:
    evidence_list = record.get("evidence_list")
    if not isinstance(evidence_list, list):
        return set()
    return {
        key
        for evidence in evidence_list
        if isinstance(evidence, dict)
        for key in [article_key(evidence)]
        if key
    }


def retrieved_keys(run: dict[str, Any]) -> list[str]:
    keys = []
    seen = set()
    retrieval = run.get("retrieval")
    if not isinstance(retrieval, dict):
        return keys
    searches = retrieval.get("searches")
    if not isinstance(searches, list):
        return keys
    for search in searches:
        if not isinstance(search, dict):
            continue
        results = search.get("results")
        if not isinstance(results, list):
            continue
        for result in results:
            key = article_key(result)
            if key and key not in seen:
                seen.add(key)
                keys.append(key)
    return keys


def retrieval_metrics(run: dict[str, Any], gold: dict[str, Any], k: int) -> dict[str, Any]:
    relevant = gold_keys(gold)
    retrieval = run.get("retrieval")
    if not isinstance(retrieval, dict) or "searches" not in retrieval:
        return {
            "gold_evidence_count": len(relevant),
            "retrieved_unique_articles": None,
            "evidence_precision_at_k": None,
            "evidence_recall_at_k": None,
            "evidence_f1_at_k": None,
            "evidence_hit_rate_at_k": None,
            "evidence_mrr": None,
            "evidence_ndcg_at_k": None,
        }
    retrieved = retrieved_keys(run)
    top = retrieved[:k]
    if not relevant:
        return {
            "gold_evidence_count": 0,
            "retrieved_unique_articles": len(retrieved),
            "evidence_precision_at_k": None,
            "evidence_recall_at_k": None,
            "evidence_f1_at_k": None,
            "evidence_hit_rate_at_k": None,
            "evidence_mrr": None,
            "evidence_ndcg_at_k": None,
        }

    hits = [key for key in top if key in relevant]
    precision = len(hits) / len(top) if top else 0.0
    recall = len(set(hits)) / len(relevant)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    first_rank = next((rank for rank, key in enumerate(top, 1) if key in relevant), None)
    mrr = 1 / first_rank if first_rank else 0.0
    dcg = sum(
        1 / math.log2(rank + 1)
        for rank, key in enumerate(top, 1)
        if key in relevant
    )
    ideal_hits = min(len(relevant), k)
    idcg = sum(1 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    return {
        "gold_evidence_count": len(relevant),
        "retrieved_unique_articles": len(retrieved),
        "evidence_precision_at_k": precision,
        "evidence_recall_at_k": recall,
        "evidence_f1_at_k": f1,
        "evidence_hit_rate_at_k": 1.0 if hits else 0.0,
        "evidence_mrr": mrr,
        "evidence_ndcg_at_k": dcg / idcg if idcg else 0.0,
    }


def normalize_fact(value: Any) -> str:
    text = str(value or "").casefold()
    return re.sub(r"\s+", "", text)


def official_retrieved_documents(run: dict[str, Any]) -> list[str]:
    """Flatten ranked result chunks in search order, removing duplicate chunks."""
    retrieval = run.get("retrieval")
    if not isinstance(retrieval, dict):
        return []
    searches = retrieval.get("searches")
    if not isinstance(searches, list):
        return []
    documents = []
    seen = set()
    for search in searches:
        if not isinstance(search, dict):
            continue
        results = search.get("results")
        if not isinstance(results, list):
            continue
        for result in results:
            if not isinstance(result, dict):
                continue
            document = result.get("document")
            if not isinstance(document, str) or not document.strip():
                continue
            key = str(result.get("chunk_id") or result.get("id") or document)
            if key in seen:
                continue
            seen.add(key)
            documents.append(document)
    return documents


def official_retrieval_metrics(
    run: dict[str, Any],
    gold: dict[str, Any],
    k: int,
) -> dict[str, Any]:
    """Calculate the MultiHop-RAG repository's retrieval metrics."""
    evidence_list = gold.get("evidence_list")
    facts = [
        normalize_fact(evidence.get("fact"))
        for evidence in evidence_list or []
        if isinstance(evidence, dict) and normalize_fact(evidence.get("fact"))
    ]
    if not facts:
        return {
            "official_hits_at_4": None,
            "official_hits_at_10": None,
            "official_map_at_10": None,
            "official_mrr_at_10": None,
        }

    retrieved = [normalize_fact(document) for document in official_retrieved_documents(run)]
    top_k = retrieved[:k]
    top_4 = retrieved[:4]
    matched_facts: set[str] = set()
    hit_ranks = []
    average_precision_sum = 0.0
    for rank, document in enumerate(top_k, start=1):
        new_matches = {
            fact for fact in facts
            if fact not in matched_facts and fact in document
        }
        if new_matches:
            matched_facts.update(new_matches)
            hit_ranks.append(rank)
            average_precision_sum += len(matched_facts) / rank
    denominator = min(len(facts), k)
    return {
        "official_hits_at_4": 1.0 if any(
            any(fact in document for fact in facts) for document in top_4
        ) else 0.0,
        "official_hits_at_10": 1.0 if hit_ranks else 0.0,
        "official_map_at_10": average_precision_sum / denominator if denominator else 0.0,
        "official_mrr_at_10": 1.0 / hit_ranks[0] if hit_ranks else 0.0,
    }


def normalize_answer(value: Any) -> str:
    text = str(value or "").casefold()
    text = re.sub(r"[^\w\s]", " ", text, flags=re.UNICODE)
    return " ".join(text.split())


def answer_metrics(run: dict[str, Any], gold: dict[str, Any]) -> dict[str, Any]:
    if (
        not isinstance(run.get("answer"), str)
        or not run.get("answer").strip()
        or not isinstance(gold.get("answer"), str)
        or not gold.get("answer").strip()
    ):
        return {
            "official_answer_accuracy": None,
            "official_answer_f1": None,
            "answer_exact_match": None,
            "answer_token_precision": None,
            "answer_token_recall": None,
            "answer_token_f1": None,
        }
    predicted = normalize_answer(run.get("answer"))
    reference = normalize_answer(gold.get("answer"))
    predicted_tokens = predicted.split()
    reference_tokens = reference.split()
    common = {}
    for token in predicted_tokens:
        if token in reference_tokens:
            common[token] = common.get(token, 0) + 1
    overlap = sum(min(count, reference_tokens.count(token)) for token, count in common.items())
    precision = overlap / len(predicted_tokens) if predicted_tokens else 0.0
    recall = overlap / len(reference_tokens) if reference_tokens else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    official_score = 1.0 if set(predicted_tokens).intersection(reference_tokens) else 0.0
    return {
        "official_answer_accuracy": official_score,
        "official_answer_f1": official_score,
        "answer_exact_match": 1.0 if predicted == reference and reference else 0.0,
        "answer_token_precision": precision,
        "answer_token_recall": recall,
        "answer_token_f1": f1,
    }


def evaluate_run(run: dict[str, Any], gold: dict[str, Any], k: int) -> dict[str, Any]:
    retrieval = run.get("retrieval", {})
    llm = run.get("llm", {})
    if not isinstance(retrieval, dict):
        retrieval = {}
    if not isinstance(llm, dict):
        llm = {}
    tool_calls = run.get("tool_calls")
    if not isinstance(tool_calls, list):
        tool_calls = []
    search_queries = retrieval.get("search_queries", [])
    if not isinstance(search_queries, list):
        search_queries = []
    normalized_queries = {
        str(query).strip().casefold()
        for query in search_queries
        if str(query).strip()
    }
    searches = retrieval.get("searches", [])
    search_result_count = 0
    if isinstance(searches, list):
        search_result_count = sum(
            len(search.get("results", []))
            for search in searches
            if isinstance(search, dict) and isinstance(search.get("results"), list)
        )
    row = {
        "agent": run.get("agent"),
        "question_id": run.get("question_id"),
        "question_type": gold.get("question_type"),
        "status": run.get("status"),
        "answer_available": int(
            isinstance(run.get("answer"), str) and bool(run.get("answer", "").strip())
        ),
        "question": run.get("question"),
        "answer": run.get("answer"),
        "tool_call_count": len(tool_calls),
        "search_count": retrieval.get("search_count", 0),
        "query_count": len(search_queries),
        "unique_query_count": len(normalized_queries),
        "search_result_count": search_result_count,
        "input_tokens": llm.get("input_tokens"),
        "output_tokens": llm.get("output_tokens"),
        "total_tokens": llm.get("total_tokens"),
        "embedding_input_tokens": retrieval.get("embedding_input_tokens"),
        "elapsed_ms": run.get("elapsed_ms"),
        "error": run.get("error"),
        "k": k,
    }
    row["max_search_termination"] = int(
        row["answer_available"] == 0
        and isinstance(retrieval.get("search_count"), int)
        and retrieval.get("search_count", 0) >= DEFAULT_MAX_SEARCHES
    )
    row["answer_success"] = int(
        row["status"] == "completed" and row["answer_available"] == 1
    )
    row.update(retrieval_metrics(run, gold, k))
    row.update(official_retrieval_metrics(run, gold, k))
    row.update(answer_metrics(run, gold))
    row["_ragas_question"] = run.get("question") or gold.get("query")
    row["_ragas_answer"] = run.get("answer")
    row["_ragas_reference"] = gold.get("answer")
    contexts = []
    searches = retrieval.get("searches", [])
    if isinstance(searches, list):
        for search in searches:
            if not isinstance(search, dict):
                continue
            results = search.get("results", [])
            if not isinstance(results, list):
                continue
            contexts.extend(
                result.get("document", "")
                for result in results
                if isinstance(result, dict) and result.get("document")
            )
    row["_ragas_contexts"] = contexts
    row["ragas_input_available"] = int(
        isinstance(row.get("_ragas_answer"), str)
        and bool(row.get("_ragas_answer", "").strip())
        and bool(contexts)
    )
    return row


def mean(values: list[Any]) -> float | None:
    numeric = [
        float(value)
        for value in values
        if isinstance(value, (int, float)) and math.isfinite(float(value))
    ]
    return statistics.mean(numeric) if numeric else None


SUMMARY_FIELDS = [
    "official_hits_at_4",
    "official_hits_at_10",
    "official_map_at_10",
    "official_mrr_at_10",
    "official_answer_accuracy",
    "official_answer_f1",
    "ragas_context_entities_recall",
    "ragas_faithfulness",
    "ragas_factual_correctness",
    "ragas_answer_relevancy",
    "ragas_context_utilization",
    "total_tokens",
    "elapsed_ms",
    "search_count",
]


def summarize(
    rows: list[dict[str, Any]],
    *,
    by_question_type: bool = False,
) -> list[dict[str, Any]]:
    summaries = []
    groups = {
        (row["agent"], row.get("question_type") or "unknown")
        for row in rows
    } if by_question_type else {
        (row["agent"], None)
        for row in rows
    }
    for agent, question_type in sorted(groups):
        subset = [
            row
            for row in rows
            if row["agent"] == agent
            and (not by_question_type or (row.get("question_type") or "unknown") == question_type)
        ]
        summary = {
            "agent": agent,
            "records": len(subset),
            "completed": sum(row["status"] == "completed" for row in subset),
            "failed": sum(row["status"] != "completed" for row in subset),
            "answer_available": sum(row.get("answer_available", 0) for row in subset),
            "answer_coverage": mean([row.get("answer_available", 0) for row in subset]),
            "answer_success": sum(row.get("answer_success", 0) for row in subset),
            "end_to_end_success_rate": mean(
                [row.get("answer_success", 0) for row in subset]
            ),
            "answer_failure_rate": mean(
                [1 - row.get("answer_success", 0) for row in subset]
            ),
            "failure_rate": mean(
                [int(row["status"] != "completed") for row in subset]
            ),
            "max_search_termination_count": sum(
                row.get("max_search_termination", 0) for row in subset
            ),
            "max_search_termination_rate": mean(
                [row.get("max_search_termination", 0) for row in subset]
            ),
            "ragas_input_available": sum(
                row.get("ragas_input_available", 0) for row in subset
            ),
            "ragas_coverage": mean(
                [row.get("ragas_input_available", 0) for row in subset]
            ),
        }
        if by_question_type:
            summary["question_type"] = question_type
        summary.update(
            {
                f"average_{field}": mean([row.get(field) for row in subset])
                for field in SUMMARY_FIELDS
            }
        )
        summary["conditional_official_answer_accuracy"] = mean(
            [row.get("official_answer_accuracy") for row in subset]
        )
        summary["conditional_official_answer_f1"] = mean(
            [row.get("official_answer_f1") for row in subset]
        )
        summary["overall_official_answer_accuracy"] = mean(
            [row.get("official_answer_accuracy") or 0.0 for row in subset]
        )
        summary["overall_official_answer_f1"] = mean(
            [row.get("official_answer_f1") or 0.0 for row in subset]
        )
        summaries.append(summary)
    return summaries


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("\n", encoding="utf-8")
        return
    rows = [
        {key: value for key, value in row.items() if not key.startswith("_")}
        for row in rows
    ]
    # RAGAS fields are added after the base row is created.  Build the
    # header from the union of all keys so optional metrics do not make CSV
    # serialization fail when they are present only on some rows.
    fields = list(rows[0])
    for row in rows[1:]:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate MultiHop-RAG agent runs.")
    parser.add_argument("--questions", type=Path, default=QUESTIONS_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--langgraph-log", type=Path, default=DEFAULT_LOGS["langgraph-tool"])
    parser.add_argument("--hermes-log", type=Path, default=DEFAULT_LOGS["hermes-skill"])
    parser.add_argument(
        "--ragas",
        action="store_true",
        help="Run optional LLM-based RAGAS metrics.",
    )
    return parser.parse_args()


def _metric_class(metrics_module: Any, names: tuple[str, ...]) -> Any:
    for name in names:
        metric = getattr(metrics_module, name, None)
        if metric is not None:
            return metric() if isinstance(metric, type) else metric
    return None


def add_ragas_metrics(rows: list[dict[str, Any]]) -> str | None:
    """Add RAGAS scores where the optional dependency and inputs are available."""
    try:
        from datasets import Dataset
        from ragas import evaluate as ragas_evaluate
        from ragas import metrics as metrics_module
        from ragas.embeddings import LangchainEmbeddingsWrapper
        from ragas.llms import LangchainLLMWrapper
        from langchain_openai import ChatOpenAI, OpenAIEmbeddings
    except ImportError as exc:
        return f"RAGAS dependencies are not installed: {exc}"

    import os

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        return "OPENAI_API_KEY is not set. Configure it in .env."

    class DefaultTemperatureLLMWrapper(LangchainLLMWrapper):
        """Prevent RAGAS 0.2 from sending 1e-8/0.3 to reasoning models."""

        def get_temperature(self, n: int) -> float:
            return 1.0

    judge_llm = DefaultTemperatureLLMWrapper(
        ChatOpenAI(
            model=RAGAS_LLM_MODEL,
            api_key=api_key,
        )
    )
    judge_embeddings = LangchainEmbeddingsWrapper(
        OpenAIEmbeddings(
            model=EMBEDDING_MODEL,
            api_key=api_key,
        )
    )

    metric_specs = {
        "ragas_faithfulness": ("Faithfulness",),
        "ragas_context_entities_recall": (
            "ContextEntityRecall",
            "ContextEntitiesRecall",
        ),
        "ragas_context_utilization": ("ContextUtilization",),
        "ragas_answer_relevancy": ("ResponseRelevancy", "AnswerRelevancy"),
        "ragas_factual_correctness": ("FactualCorrectness",),
    }
    metrics = []
    metric_names = []
    for output_name, candidates in metric_specs.items():
        metric = _metric_class(metrics_module, candidates)
        if metric is not None:
            metrics.append(metric)
            metric_names.append((output_name, getattr(metric, "name", output_name)))
    if not metrics:
        return "No compatible RAGAS metrics were found."

    for metric in metrics:
        metric.llm = judge_llm
        if hasattr(metric, "embeddings"):
            metric.embeddings = judge_embeddings

    valid_rows = [
        row
        for row in rows
        if isinstance(row.get("_ragas_question"), str)
        and isinstance(row.get("_ragas_answer"), str)
        and row.get("_ragas_answer", "").strip()
        and isinstance(row.get("_ragas_reference"), str)
        and row.get("_ragas_contexts")
    ]
    if not valid_rows:
        return "No rows contain the inputs required for RAGAS."

    dataset = Dataset.from_list(
        [
            {
                "user_input": row["_ragas_question"],
                "response": row["_ragas_answer"],
                "reference": row["_ragas_reference"],
                "retrieved_contexts": row["_ragas_contexts"],
            }
            for row in valid_rows
        ]
    )
    try:
        result = ragas_evaluate(
            dataset=dataset,
            metrics=metrics,
            raise_exceptions=False,
        )
        result_frame = result.to_pandas()
    except Exception as exc:  # RAGAS failures must not block deterministic metrics.
        return f"RAGAS evaluation failed: {exc}"

    for index, row in enumerate(valid_rows):
        if index >= len(result_frame):
            break
        for output_name, metric_name in metric_names:
            value = result_frame.iloc[index].get(metric_name)
            if value is not None:
                try:
                    row[output_name] = float(value)
                except (TypeError, ValueError):
                    row[output_name] = None
    return None


def main() -> None:
    args = parse_args()
    if args.k <= 0:
        raise SystemExit("--k must be greater than 0")
    questions = load_json(args.questions)
    if not isinstance(questions, list):
        raise SystemExit("Questions must be a JSON array")
    gold_by_id = {}
    gold_by_question = {}
    for index, record in enumerate(questions, start=1):
        question_id = str(record.get("question_id") or f"q{index:03d}")
        gold_by_id[question_id] = record
        if isinstance(record.get("query"), str):
            gold_by_question[record["query"]] = record

    rows = []
    for path in (args.langgraph_log, args.hermes_log):
        for run in load_runs(path):
            question_id = run.get("question_id")
            gold = gold_by_id.get(question_id)
            if gold is None and isinstance(run.get("question"), str):
                gold = gold_by_question.get(run["question"])
            if gold is not None and gold.get("question_type") != "null_query":
                rows.append(evaluate_run(run, gold, args.k))

    ragas_error = None
    if args.ragas:
        ragas_error = add_ragas_metrics(rows)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "per_question.csv", rows)
    summaries = summarize(rows)
    summaries_by_type = summarize(rows, by_question_type=True)
    write_csv(args.output_dir / "comparison.csv", summaries)
    write_csv(args.output_dir / "comparison_by_question_type.csv", summaries_by_type)
    summary = {
        "questions_total": sum(
            record.get("question_type") != "null_query" for record in questions
        ),
        "input_questions_total": len(questions),
        "excluded_null_query_count": sum(
            record.get("question_type") == "null_query" for record in questions
        ),
        "evaluated_records": len(rows),
        "k": args.k,
        "reported_metrics": {
            "official_retrieval": [
                "official_hits_at_4",
                "official_hits_at_10",
                "official_map_at_10",
                "official_mrr_at_10",
            ],
            "official_answer": ["official_answer_accuracy", "official_answer_f1"],
            "ragas": [
                "ragas_context_entities_recall",
                "ragas_faithfulness",
                "ragas_factual_correctness",
                "ragas_answer_relevancy",
                "ragas_context_utilization",
            ],
            "execution": [
                "total_tokens",
                "elapsed_ms",
                "search_count",
                "answer_coverage",
                "end_to_end_success_rate",
                "answer_failure_rate",
                "failure_rate",
                "max_search_termination_rate",
                "ragas_coverage",
            ],
        },
        "agents": summaries,
        "by_question_type": summaries_by_type,
    }
    if args.ragas:
        summary["ragas_error"] = ragas_error
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
