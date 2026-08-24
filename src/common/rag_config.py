from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATASET_ID = "yixuantt/MultiHopRAG"
DATASET_REVISION = "e37cfddd4286ea6c5723f159cff03289381548e4"
CORPUS_PATH = PROJECT_ROOT / "data/raw/multihop_rag/corpus.json"
QUESTIONS_PATH = PROJECT_ROOT / "data/raw/multihop_rag/MultiHopRAG.json"
INDEX_DIR = PROJECT_ROOT / "data/index/multihop_rag"
COLLECTION_NAME = "multihop_rag"

LLM_MODEL = "gpt-oss:120b"
EMBEDDING_MODEL = "text-embedding-3-small"
EMBEDDING_DIMENSIONS = 1536
CHUNK_SIZE = 256
CHUNK_OVERLAP = 20
DEFAULT_TOP_K = 5
DEFAULT_MAX_SEARCHES = 5
