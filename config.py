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
# Chat model service (Unity Gateway) — replaces the local GGUF model
# CHAT_MODEL = "system.ai.meta-llama-3-1-8b-instruc"
CHAT_MODEL = "system.ai.databricks-deepseek-v4-1-flash"
# --- RAG params ---
TOP_K = 5
MAX_TOKENS = 1024

# Sections excluded from retrieval by default. These don't describe
# what Karl can actually do. (In Databricks this is enforced by the
# high_signal column + query filter, not a Chroma where-clause.)
EXCLUDE_SECTIONS = (
    "introduction", "background",
    "references", "acknowledgments", "appendix",
)
