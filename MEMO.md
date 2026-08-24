```bash
# 実行場所：ローカル
cd /Users/yaman/Documents/NSAMP/project/20260829_nsamp
python3 -m venv .venv
source .venv/bin/activate
```

```bash
# 実行場所：ローカル
python -m src.ingestion.download_multihop_rag_corpus
```

```bash
# 実行場所：ローカル
python -m src.ingestion.download_multihop_rag_questions
```

```bash
# 実行場所：ローカル
python -m src.indexing.build_multihop_rag_index
```

```bash
# 実行場所：ローカル
python -m src.evaluation.sample_questions --per-type 100
```

```bash
# 実行場所：ローカル
python -m src.agents.langgraph_agent --all --question-file data/evaluation/sample_questions.json
```

```bash
# 実行場所：ローカル
python -m src.agents.hermes_agent --all --question-file data/evaluation/sample_questions.json
```


```bash
# 実行場所：ローカル
python -m src.evaluation.evaluate --questions data/evaluation/sample_questions.json --ragas
```





```bash
# 実行場所：ローカル
ssh root@172.16.239.103 -p 32391
```

```bash
# 実行場所：SSH接続先
ollama pull gpt-oss:120b
```

```bash
# 実行場所：ローカル
ssh -v -N -p 32391 -L 11434:localhost:11434 root@172.16.239.103
```

```bash
# 実行場所：ローカル
curl http://localhost:11434/api/tags
```

```bash
# 実行場所：ローカル
curl http://localhost:11434/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "gpt-oss:120b",
    "messages": [
      {
        "role": "user",
        "content": "OKとだけ回答してください"
      }
    ],
    "stream": false
  }'
```

```bash
# 実行場所：ローカル
openshell sandbox upload --no-git-ignore my-hermes . /sandbox/.hermes/workspace/project/
```

```bash
# 実行場所：sandbox
cp ~/.hermes/workspace/project/skills/chroma-search/SKILL.md ~/.hermes/skills/chroma-search/SKILL.md
```

```bash
# 実行場所：ローカル
hermes chat -q "hello"
```
