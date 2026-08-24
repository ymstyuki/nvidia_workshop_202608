---
name: chroma-search
description: Execute an agentic RAG workflow over the local MultiHop-RAG news article index. Use for questions that require planning searches, combining evidence across articles, checking evidence quality, and answering with grounded citations.
---

Use this skill for every question that may be answered from the local MultiHop-RAG
news article corpus.

## Agentic RAG workflow

### 1. Plan the investigation

Before searching, decompose the question into the facts needed for the answer.
Identify the main entities, organizations, events, dates, sources, comparisons,
and relationships. For a multi-hop question, keep an internal checklist of the
required facts and the article or source that should support each fact.

Do not search the entire question blindly when it contains several independent
claims. Start with the most distinctive entity or relationship.

### 2. Run the initial search

Formulate a concise English query for the first missing fact. Include distinctive
names, organizations, dates, or relationships when available. Use the exact
`run_id` supplied by the agent.

```bash
cd ~/.hermes/workspace/project
source .venv/bin/activate
python -m src.retrieval.chroma_search "<search query>" --agent hermes-skill --run-id "<run_id>"
```

### 3. Inspect and record evidence

Read the returned chunks, not only their titles or similarity order. For each
useful result, identify:

- the article title and source;
- the URL and publication date;
- the exact text supporting a required fact;
- whether the result supports, contradicts, or does not address the fact.

Treat multiple chunks from one article as one source when checking whether a
multi-hop question has been covered. Do not treat semantically related text as
proof unless it supports the specific claim in the question.

### 4. Check coverage and answerability

After each search, compare the evidence with the internal checklist.

- For an inference question, verify every fact needed to derive the entity or
  conclusion.
- For a comparison question, verify both sides before deciding Yes or No.
- For a temporal question, verify the dates, event order, and claimed change.
- For an information-deficient question, verify that the requested conclusion is
  actually supported before answering.

Also check for conflicts between sources. Do not silently choose one conflicting
claim without explaining the conflict.

### 5. Reformulate and search again

If a required fact is missing, ambiguous, or supported only by a weakly related
chunk, create a new query focused on that specific gap. Use a meaningful
reformulation: change the target entity, source, date, relation, or missing fact.
Do not repeat an identical query or search merely to fill the search budget.

Use no more than five searches for one user request. Stop earlier when every
required fact is adequately supported.

The search tool enforces this limit. If it reports that the maximum search
count has been reached, do not attempt another search. Produce the best final
answer from the evidence already collected, or explicitly state that the
evidence is insufficient.

### 6. Produce the answer

Answer in English and use only the retrieved evidence. For a direct question,
state the answer first and then give a concise explanation. For Yes/No questions,
state Yes or No first, followed by the evidence for both sides. For insufficient
evidence, say so explicitly instead of guessing.

Cite the document ID, title, source, publication date, and URL when available.
Do not cite an article merely because it appeared in the results; cite it only
when its content supports the statement.

Always pass the exact `run_id` supplied by the agent. Never create a new ID.
