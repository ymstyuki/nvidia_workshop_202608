"""
Usage:
python -m src.agents.langgraph_agent --all --question-file data/evaluation/sample_questions.json
"""

import argparse
import json
import os
import sys
import time
import uuid
from pathlib import Path
from typing import Annotated, List, Literal, TypedDict

from dotenv import load_dotenv
from langchain_core.messages import BaseMessage, SystemMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from pydantic import BaseModel, Field

from src.common.logging import (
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
    DEFAULT_TOP_K,
    DEFAULT_MAX_SEARCHES,
    LLM_MODEL,
    QUESTIONS_PATH,
)
from src.retrieval.chroma_search import search


load_dotenv()


CHAT_MODEL = LLM_MODEL
OLLAMA_BASE_URL = "http://127.0.0.1:11434/v1"
MAX_SEARCHES = DEFAULT_MAX_SEARCHES


class AgentState(TypedDict):
    messages: Annotated[List[BaseMessage], add_messages]


class SearchInput(BaseModel):
    query: str = Field(
        description="A concise English query for searching MultiHop-RAG news article chunks."
    )


def create_search_tool(run_id: str):
    search_count = 0

    @tool(args_schema=SearchInput)
    def search_corpus(query: str) -> str:
        """Search the local MultiHop-RAG news article index."""
        nonlocal search_count
        if search_count >= MAX_SEARCHES:
            return json.dumps(
                {"error": f"Maximum search count ({MAX_SEARCHES}) reached."},
                ensure_ascii=False,
            )
        search_count += 1
        try:
            results = search(
                query=query,
                top_k=DEFAULT_TOP_K,
                chroma_path=INDEX_DIR,
                collection_name=COLLECTION_NAME,
                agent="langgraph-tool",
                run_id=run_id,
            )
        except (ValueError, RuntimeError) as exc:
            return json.dumps({"error": str(exc)}, ensure_ascii=False)

        return json.dumps({"query": query, "results": results}, ensure_ascii=False)

    return search_corpus


def create_model():
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise SystemExit("OPENAI_API_KEY is not set")

    kwargs = {
        "model": CHAT_MODEL,
        "temperature": 0.0,
        "api_key": api_key,
        "base_url": OLLAMA_BASE_URL,
        "timeout": 120.0,
        "max_retries": 0,
    }

    return ChatOpenAI(**kwargs)


SYSTEM_PROMPT = f"""
You are a research assistant for the MultiHop-RAG news article corpus ({DATASET_ID}).

Answer the user's question using evidence from the local corpus search tool.
You MUST use the search_corpus tool before answering. You may call the tool
more than once with different queries when the first result is insufficient.

Use only information supported by the retrieved article chunks. Do not invent facts.
When citing evidence, include the document ID, article title, source, and URL
when available. The retrieved chunks may belong to the same source article.
If the evidence is insufficient, say so clearly.
Answer in English.
""".strip()


def build_graph(run_id: str):
    model = create_model()
    tools = [create_search_tool(run_id)]
    model_with_tools = model.bind_tools(tools)

    def call_model(state: AgentState):
        started_at = time.perf_counter()
        messages = [SystemMessage(content=SYSTEM_PROMPT), *state["messages"]]
        response = model_with_tools.invoke(messages)
        usage = token_usage(response)
        write_event(
            "llm_call",
            agent="langgraph-tool",
            run_id=run_id,
            model=CHAT_MODEL,
            elapsed_ms=round((time.perf_counter() - started_at) * 1000, 2),
            **usage,
        )
        write_cli_event(
            "llm_call",
            agent="langgraph-tool",
            run_id=run_id,
            model=CHAT_MODEL,
            input_tokens=usage.get("input_tokens"),
            output_tokens=usage.get("output_tokens"),
            total_tokens=usage.get("total_tokens"),
            elapsed_ms=round((time.perf_counter() - started_at) * 1000, 2),
        )
        return {"messages": [response]}

    def finalize(state: AgentState):
        started_at = time.perf_counter()
        messages = [
            SystemMessage(
                content=(
                    f"{SYSTEM_PROMPT}\n\n"
                    "The search budget has been exhausted. Do not call any tool. "
                    "Provide the best final answer using only the evidence already retrieved."
                )
            ),
            *state["messages"],
        ]
        response = model.invoke(messages)
        usage = token_usage(response)
        write_event(
            "llm_call",
            agent="langgraph-tool",
            run_id=run_id,
            model=CHAT_MODEL,
            phase="finalize",
            elapsed_ms=round((time.perf_counter() - started_at) * 1000, 2),
            **usage,
        )
        return {"messages": [response]}

    def should_continue(
        state: AgentState,
    ) -> Literal["continue", "finalize", "end"]:
        last_message = state["messages"][-1]
        if not getattr(last_message, "tool_calls", None):
            return "end"

        completed_searches = sum(
            1 for message in state["messages"] if getattr(message, "type", None) == "tool"
        )
        if completed_searches >= MAX_SEARCHES:
            return "finalize"
        return "continue"

    graph_builder = StateGraph(state_schema=AgentState)
    graph_builder.add_node("llm", call_model)
    graph_builder.add_node("tools", ToolNode(tools))
    graph_builder.add_node("finalize", finalize)

    graph_builder.add_edge(START, "llm")
    graph_builder.add_conditional_edges(
        "llm",
        should_continue,
        {
            "continue": "tools",
            "finalize": "finalize",
            "end": END,
        },
    )
    graph_builder.add_edge("tools", "llm")
    graph_builder.add_edge("finalize", END)

    return graph_builder.compile()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a ReAct agent over the MultiHop-RAG news article index."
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
    reset_run_log("langgraph-tool")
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
    os.environ["RAG_AGENT"] = "langgraph-tool"
    os.environ["RAG_RUN_ID"] = run_id
    write_event(
        "run_start",
        agent="langgraph-tool",
        run_id=run_id,
        question_id=question_id,
        question=question,
        user_query=question,
        model=CHAT_MODEL,
        embedding_model=EMBEDDING_MODEL,
        embedding_dimensions=EMBEDDING_DIMENSIONS,
        dataset=DATASET_ID,
        collection=COLLECTION_NAME,
    )
    write_cli_event(
        "run_start",
        agent="langgraph-tool",
        run_id=run_id,
        question_id=question_id,
        user_query=question,
    )

    try:
        graph = build_graph(run_id)
        result = graph.invoke(
            {"messages": [("user", question)]},
            config={"recursion_limit": 2 * MAX_SEARCHES + 4},
        )
        answer = result["messages"][-1].content
        if not isinstance(answer, str) or not answer.strip():
            raise RuntimeError("LangGraph returned an empty final answer.")
        answer = answer.strip()
        print(answer)
    except Exception as exc:
        write_run_summary(
            agent="langgraph-tool",
            run_id=run_id,
            question_id=question_id,
            question=question,
            answer=None,
            started_at=started_at,
            status="failed",
            error=str(exc),
        )
        raise
    else:
        write_run_summary(
            agent="langgraph-tool",
            run_id=run_id,
            question_id=question_id,
            question=question,
            answer=answer,
            started_at=started_at,
            status="completed",
        )


def main() -> None:
    args = parse_args()
    if args.all:
        if args.question:
            raise SystemExit("Do not combine --all with a question argument.")
        run_all_questions(args.question_file)
        return
    if not args.question:
        raise SystemExit("Provide a question or use --all.")
    reset_run_log("langgraph-tool")
    print(f"[cli] {args.question}\n")
    run_question("cli", args.question)


if __name__ == "__main__":
    main()
