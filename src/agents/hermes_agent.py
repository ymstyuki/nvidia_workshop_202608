"""
Usage:
python -m src.agents.hermes_agent --all --question-file data/evaluation/sample_questions.json
"""

import argparse
import json
import os
import subprocess
import sys
import time
import uuid
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

from src.common.logging import (
    event_log_path,
    reset_run_log,
    token_usage,
    write_cli_event,
    write_event,
    write_run_summary,
)
from src.common.rag_config import (
    COLLECTION_NAME,
    DATASET_ID,
    EMBEDDING_DIMENSIONS,
    EMBEDDING_MODEL,
    INDEX_DIR,
    LLM_MODEL,
    DEFAULT_MAX_SEARCHES,
    QUESTIONS_PATH,
)


load_dotenv()


HERMES_BASE_URL = "http://127.0.0.1:8642/v1"
CHAT_MODEL = "my-hermes"
INFERENCE_MODEL = LLM_MODEL
MAX_SEARCHES = DEFAULT_MAX_SEARCHES
AGENT_NAME = "hermes-skill"
HERMES_SANDBOX_NAME = os.getenv("HERMES_SANDBOX_NAME", "my-hermes")
HERMES_SANDBOX_PROJECT = os.getenv(
    "HERMES_SANDBOX_PROJECT",
    "/sandbox/.hermes/workspace/project",
)
HERMES_SANDBOX_SEARCH_LOG = (
    f"{HERMES_SANDBOX_PROJECT}/data/agent_logs/{AGENT_NAME}/search_events.jsonl"
)


SYSTEM_PROMPT_TEMPLATE = """
You answer questions using the MultiHop-RAG news article corpus.

Use only evidence retrieved by the chroma-search skill from the local corpus.
Use the skill no more than {max_searches} times for this request.
Do not invent facts. Cite the document ID, article title, publication source,
and URL when available. Multiple retrieved chunks may belong to one article.
If the evidence is insufficient, say so.
Answer in English.

Current run_id: {run_id}
Pass this exact run_id to the search command.
""".strip()


def system_prompt(run_id: str) -> str:
    return SYSTEM_PROMPT_TEMPLATE.format(run_id=run_id, max_searches=MAX_SEARCHES)


def create_client() -> OpenAI:
    api_key = os.getenv("HERMES_API_KEY")
    if not api_key:
        raise SystemExit("HERMES_API_KEY is not set")

    return OpenAI(
        base_url=HERMES_BASE_URL,
        api_key=api_key,
        timeout=120.0,
        max_retries=0,
    )


def ask_hermes(question: str, run_id: str) -> str:
    started_at = time.perf_counter()
    response = create_client().chat.completions.create(
        model=CHAT_MODEL,
        messages=[
            {"role": "system", "content": system_prompt(run_id)},
            {
                "role": "user",
                "content": f"/chroma-search {question}",
            },
        ],
        temperature=0.0,
    )

    usage = token_usage(response)
    write_event(
        "llm_call",
        agent=AGENT_NAME,
        run_id=run_id,
        model=INFERENCE_MODEL,
        api_model=CHAT_MODEL,
        elapsed_ms=round((time.perf_counter() - started_at) * 1000, 2),
        **usage,
    )
    write_cli_event(
        "llm_call",
        agent=AGENT_NAME,
        run_id=run_id,
        model=INFERENCE_MODEL,
        input_tokens=usage.get("input_tokens"),
        output_tokens=usage.get("output_tokens"),
        total_tokens=usage.get("total_tokens"),
        elapsed_ms=round((time.perf_counter() - started_at) * 1000, 2),
    )

    content = response.choices[0].message.content
    if not content:
        raise RuntimeError("Hermes returned an empty response.")
    return content.strip()


def reset_sandbox_search_log() -> None:
    """Remove the previous stable search log from the Hermes sandbox."""
    try:
        subprocess.run(
            [
                "openshell",
                "sandbox",
                "exec",
                "-n",
                HERMES_SANDBOX_NAME,
                "--no-tty",
                "--",
                "rm",
                "-f",
                HERMES_SANDBOX_SEARCH_LOG,
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=120,
        )
    except (FileNotFoundError, subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
        detail = getattr(exc, "stderr", "") or str(exc)
        print(
            f"warning: could not reset Hermes sandbox search log: {detail.strip()}",
            file=sys.stderr,
        )


def sync_stable_sandbox_events(run_id: str) -> bool:
    """Download the shared sandbox search log and extract this run's events."""
    local_event_path = event_log_path(run_id, AGENT_NAME)
    local_event_path.parent.mkdir(parents=True, exist_ok=True)
    download_path = event_log_path(run_id, AGENT_NAME).with_name(
        f"{run_id}.sandbox-search.jsonl"
    )
    try:
        subprocess.run(
            [
                "openshell",
                "sandbox",
                "download",
                HERMES_SANDBOX_NAME,
                HERMES_SANDBOX_SEARCH_LOG,
                str(download_path),
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=120,
        )
    except (FileNotFoundError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
        download_path.unlink(missing_ok=True)
        return False

    found_run = False
    try:
        with download_path.open(encoding="utf-8") as source, local_event_path.open(
            "a", encoding="utf-8"
        ) as target:
            for line in source:
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if record.get("run_id") != run_id:
                    continue
                found_run = True
                target.write(json.dumps(record, ensure_ascii=False) + "\n")
    finally:
        download_path.unlink(missing_ok=True)
        reset_sandbox_search_log()
    return found_run


def sync_sandbox_events(run_id: str, started_wall_time: float) -> None:
    """Copy this run's Skill search events from the Hermes sandbox."""
    if sync_stable_sandbox_events(run_id):
        return

    local_event_path = event_log_path(run_id, AGENT_NAME)
    local_event_path.parent.mkdir(parents=True, exist_ok=True)
    exact_remote_path = (
        f"{HERMES_SANDBOX_PROJECT}/data/agent_logs/"
        f"{AGENT_NAME}/.runs/{run_id}.jsonl"
    )

    try:
        listing = subprocess.run(
            [
                "openshell",
                "sandbox",
                "exec",
                "-n",
                HERMES_SANDBOX_NAME,
                "--no-tty",
                "--",
                "find",
                f"{HERMES_SANDBOX_PROJECT}/data/agent_logs",
                "-type",
                "f",
                "-path",
                "*/.runs/*.jsonl",
                "-printf",
                "%T@ %p\\n",
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=120,
        )
    except FileNotFoundError:
        print(
            "warning: openshell command not found; sandbox logs were not synced.",
            file=sys.stderr,
        )
        return
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
        detail = getattr(exc, "stderr", "") or str(exc)
        print(
            f"warning: could not sync Hermes sandbox logs: {detail.strip()}",
            file=sys.stderr,
        )
        return

    candidates = []
    exact_found = False
    for line in listing.stdout.splitlines():
        try:
            modified_at, remote_path = line.split(" ", 1)
            modified_at = float(modified_at)
        except ValueError:
            continue
        if remote_path == exact_remote_path:
            candidates = [remote_path]
            exact_found = True
            break
        if modified_at >= started_wall_time - 5:
            candidates.append(remote_path)

    if not exact_found and candidates:
        print(
            "warning: Hermes did not provide the host run_id; syncing recent sandbox event logs.",
            file=sys.stderr,
        )
    if not candidates:
        print(
            "warning: no recent Hermes sandbox event log was found.",
            file=sys.stderr,
        )
        return

    for index, remote_path in enumerate(candidates):
        download_path = local_event_path.with_name(
            f"{run_id}.sandbox-{index}.jsonl"
        )
        try:
            subprocess.run(
                [
                    "openshell",
                    "sandbox",
                    "download",
                    HERMES_SANDBOX_NAME,
                    remote_path,
                    str(download_path),
                ],
                check=True,
                capture_output=True,
                text=True,
                timeout=120,
            )
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
            detail = getattr(exc, "stderr", "") or str(exc)
            print(
                f"warning: could not download Hermes sandbox log {remote_path}: {detail.strip()}",
                file=sys.stderr,
            )
            continue

        try:
            with download_path.open(encoding="utf-8") as source:
                with local_event_path.open("a", encoding="utf-8") as target:
                    for line in source:
                        if not line.strip():
                            continue
                        try:
                            record = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        source_run_id = record.get("run_id")
                        if source_run_id != run_id:
                            record["source_run_id"] = source_run_id
                            record["run_id"] = run_id
                        target.write(json.dumps(record, ensure_ascii=False) + "\n")
        finally:
            download_path.unlink(missing_ok=True)



def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Ask Hermes Agent about the MultiHop-RAG news article corpus."
    )
    parser.add_argument("question", nargs="?")
    parser.add_argument(
        "--all",
        action="store_true",
        help="Run every question in MultiHopRAG.json sequentially.",
    )
    parser.add_argument("--question-file", type=Path, default=QUESTIONS_PATH)
    return parser.parse_args()


def load_questions(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        raise SystemExit(f"Question file does not exist: {path}")
    try:
        records = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise SystemExit(f"Invalid question JSON: {path}") from exc
    if not isinstance(records, list):
        raise SystemExit(f"Expected a JSON array: {path}")
    questions = []
    for index, record in enumerate(records, start=1):
        if not isinstance(record, dict) or not isinstance(record.get("query"), str):
            raise SystemExit(f"Invalid question record at index={index}: {path}")
        questions.append(
            {
                "question_id": str(record.get("question_id") or f"q{index:03d}"),
                "question": record["query"],
            }
        )
    return questions


def run_all_questions(path: Path) -> None:
    reset_run_log(AGENT_NAME)
    reset_sandbox_search_log()
    questions = load_questions(path)
    total = len(questions)
    print(f"[batch] questions={total} file={path}", file=sys.stderr)
    for index, item in enumerate(questions, start=1):
        print(
            f"[batch] progress={index}/{total} question_id={item['question_id']}",
            file=sys.stderr,
        )
        try:
            run_question(item["question_id"], item["question"])
        except Exception as exc:
            print(
                f"[batch] failed question_id={item['question_id']} error={exc}",
                file=sys.stderr,
            )


def run_question(question_id: str, question: str) -> None:
    run_id = str(uuid.uuid4())
    started_at = time.perf_counter()
    started_wall_time = time.time()
    write_event(
        "run_start",
        agent=AGENT_NAME,
        run_id=run_id,
        question_id=question_id,
        question=question,
        user_query=question,
        model=INFERENCE_MODEL,
        api_model=CHAT_MODEL,
        embedding_model=EMBEDDING_MODEL,
        embedding_dimensions=EMBEDDING_DIMENSIONS,
        dataset=DATASET_ID,
        index_dir=str(INDEX_DIR),
        collection=COLLECTION_NAME,
    )
    write_cli_event(
        "run_start",
        agent=AGENT_NAME,
        run_id=run_id,
        question_id=question_id,
        user_query=question,
    )

    answer = None
    error = None
    status = "completed"
    try:
        answer = ask_hermes(question, run_id)
        print(answer)
    except Exception as exc:
        status = "failed"
        error = str(exc)
    finally:
        sync_sandbox_events(run_id, started_wall_time)
        write_run_summary(
            agent=AGENT_NAME,
            run_id=run_id,
            question_id=question_id,
            question=question,
            answer=answer,
            started_at=started_at,
            status=status,
            error=error,
        )
    if error:
        raise RuntimeError(error)


def main() -> None:
    args = parse_args()
    if args.all:
        if args.question:
            raise SystemExit("Do not combine --all with a question argument.")
        run_all_questions(args.question_file)
        return
    if not args.question:
        raise SystemExit("Provide a question or use --all.")
    reset_run_log(AGENT_NAME)
    reset_sandbox_search_log()
    print(f"[cli] {args.question}\n")
    run_question("cli", args.question)


if __name__ == "__main__":
    main()
