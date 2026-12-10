"""Configuration for the Career RAG chatbot on Databricks."""

# --- Author ---
AUTHOR_NAME = "Karl Jaehnig"
AUTHOR_CITATION_PATTERNS = [r"Jaehnig", r"J\." + r"\s*Jaehnig"]

# --- Databricks resources ---
CHUNKS_TABLE = "career_rag.portfolio.chunks"
INDEX_NAME = "career_rag.portfolio.chunks_index_v2"
VS_ENDPOINT = "career-rag-endpoint"

# Managed-embedding endpoint used by the Vector Search index
EMBED_MODEL = "databricks-gte-large-en"
# Chat model service (Unity Gateway) — replaces the local GGUF model.
# Verified live through the full RAG pipeline: plain string content,
# finish_reason stop, ~130 completion tokens. app.py's generate() still
# joins text-parts if a reasoning model ever returns a list.
CHAT_MODEL = "system.ai.qwen3-next-80b-a3b-instruct"

# --- RAG params ---
TOP_K = 5
MAX_TOKENS = 2048

# Sections excluded from retrieval by default. These don't describe
# what Karl can actually do. (In Databricks this is enforced by the
# high_signal column + query filter, not a Chroma where-clause.)
EXCLUDE_SECTIONS = (
    "introduction", "background",
    "references", "acknowledgments", "appendix",
)

# --- Public-exposure limits (free hosting; every visitor shares the
# service principal's quota, so the app defends itself) ---
MAX_QUESTION_CHARS = 500
SESSION_MAX_QUESTIONS = 15
GLOBAL_MAX_PER_MINUTE = 20
