# MultiHop-RAG Agent Comparison

MultiHop-RAGのニュース記事コーパスを共通のChromaインデックスで検索し、LangGraph Tool AgentとHermes Skill Agentの検索・回答動作を比較するプロジェクトです。

## 目次

0. ディレクトリ構造
1. 環境構築
2. MultiHop-RAGデータの取得
3. Chromaインデックスの作成
4. Ollamaの起動と接続
5. 検索の確認
6. LangGraph Agentの実行
7. Hermes Agentの実行
8. Hermes sandboxへの配置
9. ログ
10. 評価
11. 設定と比較条件
12. ファイルを更新した場合

## 0. ディレクトリ構造

```text
20260829_nsamp/
├── data/
│   ├── agent_logs/
│   │   ├── hermes-skill/
│   │   └── langgraph-tool/
│   ├── evaluation/
│   │   ├── sample_questions.json
│   │   └── sample_manifest.json
│   ├── index/
│   │   └── multihop_rag/
│   └── raw/
│       └── multihop_rag/
│           ├── corpus.json
│           └── MultiHopRAG.json
├── skills/
│   └── chroma-search/SKILL.md
├── src/
│   ├── agents/{hermes_agent.py,langgraph_agent.py}
│   ├── common/{cli_logging.py,logging.py,rag_config.py}
│   ├── indexing/build_multihop_rag_index.py
│   ├── ingestion/{download_multihop_rag_corpus.py,download_multihop_rag_questions.py}
│   ├── retrieval/chroma_search.py
│   └── evaluation/{sample_questions.py,evaluate.py}
├── .env
├── requirements.txt
└── README.md
```

`data/raw`、`data/index`、`data/agent_logs`、評価結果CSV/JSONはGit管理対象外です。
再現に必要な`sample_questions.json`と`sample_manifest.json`だけGit管理対象にできます。

## 1. 環境構築

```bash
# 実行場所：手元のPC（リポジトリのルート）
cd /Users/yaman/Documents/NSAMP/project/20260829_nsamp

# 実行場所：手元のPC（リポジトリのルート）
python3 -m venv .venv

# 実行場所：手元のPC（リポジトリのルート）
source .venv/bin/activate

# 実行場所：手元のPC（venv有効化後）
pip install -r requirements.txt
```

`.env`には次を設定します。

```dotenv
OPENAI_API_KEY=<OpenAI API key>
HERMES_API_KEY=<Hermes gateway token>
```

## 2. MultiHop-RAGデータの取得

公式Hugging Faceデータセット`yixuantt/MultiHopRAG`から、検索対象の`corpus.json`と、質問・回答・質問タイプ・根拠記事を含む`MultiHopRAG.json`を取得します。

```bash
# 実行場所：手元のPC（venv有効化後、リポジトリのルート）
python -m src.ingestion.download_multihop_rag_corpus

# 実行場所：手元のPC（venv有効化後、リポジトリのルート）
python -m src.ingestion.download_multihop_rag_questions
```

既存JSONが有効なら再ダウンロードしません。ダウンロード中は`.part`へ保存し、完了後にリネームします。

## 3. Chromaインデックスの作成

記事本文を256トークン、オーバーラップ20トークンで分割し、`text-embedding-3-small`（1536次元）で埋め込みます。Chromaには本文と記事ID、タイトル、出典、公開日時、URLなどのメタデータを保存します。

```bash
# 実行場所：手元のPC（venv有効化後、リポジトリのルート）
python -m src.indexing.build_multihop_rag_index
```

動作確認用に一部だけ処理する場合は次を使います。

```bash
# 実行場所：手元のPC（venv有効化後、リポジトリのルート）
python -m src.indexing.build_multihop_rag_index --max-documents 10
```

決定的なIDで`upsert`するため、同じ設定で再実行できます。別設定で作り直す場合は、`data/index/multihop_rag`を削除してから実行してください。インデックス作成中は検索を実行しないでください。

## 4. Ollamaの起動と接続

LangGraph Agentは、AI-Stack上のOllamaにSSHトンネル経由で接続します。まずAI-StackでOllamaコンテナを起動し、表示されたSSH接続情報を使用します。

```bash
# 実行場所：手元のPC
ssh root@172.16.239.103 -p 32391
```

```bash
# 実行場所：AI-StackのSSH接続先
ollama pull gpt-oss:120b
```

SSH接続先のOllamaを手元の`11434`へ転送します。ポート番号と接続先は環境に合わせて変更してください。

```bash
# 実行場所：手元のPC
ssh -v -N -p 32391 -L 11434:localhost:11434 root@172.16.239.103
```

別のターミナルから疎通を確認します。

```bash
# 実行場所：手元のPC
curl http://localhost:11434/api/tags
```

```bash
# 実行場所：手元のPC
curl http://localhost:11434/v1/chat/completions -H 'Content-Type: application/json' -d '{"model":"gpt-oss:120b","messages":[{"role":"user","content":"OKとだけ回答してください"}],"stream":false}'
```

## 5. 検索の確認

LangGraph、Hermes Skill、CLIは同じ検索関数を使用します。

```bash
# 実行場所：手元のPC（venv有効化後、リポジトリのルート）
python -m src.retrieval.chroma_search "Who was the first person to win both awards?"
```

検索結果はJSONで標準出力に表示され、`chunk_id`、`document_id`、本文、メタデータ、距離、順位を含みます。

## 6. LangGraph Agentの実行

LangGraph版は`search_corpus`ツールを呼び出す明示的な状態グラフです。LLMにはOllamaのOpenAI互換エンドポイントを使用します。

```bash
# 実行場所：手元のPC（Ollamaへ接続できる環境）
python -m src.agents.langgraph_agent "Who was the first person to win both awards?"
```

評価用質問セットを順番に実行する場合は、質問ファイルを明示します。各質問は`question_id`で個別にログへ保存されます。

```bash
# 実行場所：手元のPC（Ollamaへ接続できる環境）
python -m src.agents.langgraph_agent --all --question-file data/evaluation/sample_questions.json
```

設定はChat model=`gpt-oss:120b`、Ollama endpoint=`http://127.0.0.1:11434/v1`、Embedding=`text-embedding-3-small`、top-k=5、最大検索回数=5です。

## 7. Hermes Agentの実行

Hermes版はホスト側からHermes AgentのOpenAI互換APIを呼び出し、Hermesが`chroma-search` Skillを実行します。

```bash
# 実行場所：手元のPC（Hermes APIへ接続できる環境）
python -m src.agents.hermes_agent "Who was the first person to win both awards?"
```

評価用質問セットを順番に実行する場合は、次を使用します。

```bash
# 実行場所：手元のPC（Hermes APIへ接続できる環境）
python -m src.agents.hermes_agent --all --question-file data/evaluation/sample_questions.json
```

設定はHermes endpoint=`http://127.0.0.1:8642/v1`、API model=`my-hermes`、推論モデル=`gpt-oss:120b`、Embedding=`text-embedding-3-small`、top-k=5、最大検索回数=5です。

## 8. Hermes sandboxへの配置

プロジェクト全体をsandboxへアップロードします。生成済みデータも含める場合は`--no-git-ignore`を付けます。

```bash
# 実行場所：手元のPC（リポジトリのルート）
openshell sandbox upload --no-git-ignore my-hermes . /sandbox/.hermes/workspace/project/
```

```bash
# 実行場所：sandbox内
cd ~/.hermes/workspace/project

# 実行場所：sandbox内
python3 -m venv .venv

# 実行場所：sandbox内
source .venv/bin/activate

# 実行場所：sandbox内
pip install -r requirements.txt

# 実行場所：sandbox内
mkdir -p ~/.hermes/skills/chroma-search

# 実行場所：sandbox内
cp ~/.hermes/workspace/project/skills/chroma-search/SKILL.md ~/.hermes/skills/chroma-search/SKILL.md
```

外部のOpenAI Embeddings APIへ接続する場合は、sandboxのネットワークポリシーで`api.openai.com:443`の`POST /v1/embeddings`を許可してください。

## 9. ログ

```text
data/agent_logs/langgraph-tool/runs.jsonl
data/agent_logs/hermes-skill/runs.jsonl
```

1実行1行のサマリーに、質問、回答、状態、実行時間、LLM呼び出し回数、input/output/total token、検索回数、検索クエリ、チャンクID、記事ID、距離、検索時の埋め込みトークン数を記録します。

実行中のCLIには、同じ実行IDに紐づく`run_start`、`tool_call`、`search`、`llm_call`、`run_summary`を標準エラー出力へ1行JSONで表示します。回答本文は標準出力へ出るため、回答と実行ログを分離できます。

```bash
# 実行場所：手元のPC
python -m src.agents.langgraph_agent "質問" > answer.txt 2> run.log
```

Hermes Skillの検索イベントはsandbox内の一時イベントログに出力されます。ホスト側の`src.agents.hermes_agent`は実行終了時に取得し、ホスト側の`data/agent_logs/hermes-skill/runs.jsonl`へ統合します。ホスト側に検索イベント専用の永続ファイルは作成しません。

```bash
# 実行場所：手元のPC
tail -f data/agent_logs/langgraph-tool/runs.jsonl

# 実行場所：手元のPC
tail -f data/agent_logs/hermes-skill/runs.jsonl
```

## 10. 評価

評価用質問セットは、`null_query`を除外し、`comparison_query`、`inference_query`、`temporal_query`から同数を固定シードで抽出します。

```bash
# 実行場所：手元のPC（venv有効化後）
python -m src.evaluation.sample_questions --per-type 100
```

生成される評価用質問セットは次のとおりです。

```text
data/evaluation/sample_questions.json
data/evaluation/sample_manifest.json
```

少量の確認を各タイプ10問、合計30問で実行する場合は次のように指定します。

```bash
# 実行場所：手元のPC（venv有効化後）
python -m src.evaluation.sample_questions --per-type 10
```

元データの`question_id`を保持するため、Agentログと正しく結合できます。同じ質問セットを両Agentに順番に与えます。

```bash
# 実行場所：手元のPC（venv有効化後）
python -m src.agents.langgraph_agent --all --question-file data/evaluation/sample_questions.json

# 実行場所：手元のPC（venv有効化後）
python -m src.agents.hermes_agent --all --question-file data/evaluation/sample_questions.json
```

Agentの実行ログと評価用質問セットを比較します。

```bash
# 実行場所：手元のPC（venv有効化後）
python -m src.evaluation.evaluate --questions data/evaluation/sample_questions.json
```

結果は次に保存されます。

```text
data/evaluation/per_question.csv
data/evaluation/comparison.csv
data/evaluation/comparison_by_question_type.csv
data/evaluation/summary.json
```

標準評価では、MultiHop-RAG公式準拠の検索・回答指標に加え、検索回数、トークン数、実行時間、回答カバレッジ、失敗率を計算します。`null_query`はサンプリング時と評価時の両方で除外します。
RAGASのLLM評価を追加する場合は、`OPENAI_API_KEY`を設定した上で次を実行します。
RAGASの判定LLMは`gpt-5.6-luna`、判定用Embeddingは`text-embedding-3-small`です。

```bash
# 実行場所：手元のPC（venv有効化後）
python -m src.evaluation.evaluate --questions data/evaluation/sample_questions.json --ragas
```

RAGASの入力が不足している質問はRAGASの判定対象から除外し、`ragas_coverage`として記録します。回答がない質問は、全体の回答精度では失敗として扱い、回答できた質問だけの条件付き品質と分けて集計します。

公式準拠指標：

```text
Hits@4 / Hits@10 / MAP@10 / MRR@10
Official Answer Accuracy / Official Answer F1
```

RAGAS指標：

```text
Context Entities Recall
Faithfulness
Factual Correctness
Answer Relevancy
Context Utilization
```

完遂性・コスト指標：

```text
Total Tokens / Elapsed Time / Search Count
Answer Coverage / End-to-End Success Rate / Failure Rate
Max Search Termination Rate / RAGAS Coverage
```

## 11. 設定と比較条件

共通設定は`src/common/rag_config.py`に集約しています。

| 項目 | 設定 |
|---|---|
| データセット | `yixuantt/MultiHopRAG` |
| LLM | `gpt-oss:120b` |
| 検索対象 | `data/index/multihop_rag` |
| Chroma collection | `multihop_rag` |
| Embedding model | `text-embedding-3-small` |
| Embedding dimensions | `1536` |
| Chunk size | `256` tokens |
| Chunk overlap | `20` tokens |
| Top-k | `5` |
| 最大検索回数 | `5` |
| Temperature | `0.0` |
| LLM request timeout | `120` seconds |
| LLM retries | `0` |

比較対象は、検索計画・ツール呼び出しを状態グラフで制御するLangGraph版と、検索制御を自然言語Skillとして外部化したHermes版です。両者は同じ検索関数と同じインデックスを使用します。

Agent評価時の`top_k=5`と最大検索回数5回は、Skillの指示だけでなく`src/retrieval/chroma_search.py`でも検査・強制します。LangGraphは検索上限到達後にfinalize処理へ進み、HermesはSkillと共通検索関数の上限に従って最終回答へ進みます。

LangGraphはローカルのOllama OpenAI-compatible API、HermesはHermes OpenAI-compatible APIとsandboxを使用します。この実行経路の違いは、Tool AgentとSkill Agentの比較対象に含まれます。

## 12. ファイルを更新した場合

```bash
# 実行場所：手元のPC（リポジトリのルート）
openshell sandbox upload --no-git-ignore my-hermes . /sandbox/.hermes/workspace/project/
```

Skillを更新した場合はsandbox内のSkillも上書きし、必要に応じてHermes Agentを再起動します。

```bash
# 実行場所：sandbox内
cp ~/.hermes/workspace/project/skills/chroma-search/SKILL.md ~/.hermes/skills/chroma-search/SKILL.md
```
