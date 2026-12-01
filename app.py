"""Career RAG chatbot — Databricks port of the local Streamlit app.

Retrieval: Databricks Vector Search, hybrid semantic + keyword mode
(replacing ChromaDB and the manual entity-lock keyword pass).
Generation: system.ai.meta-llama-3-1-8b-instruct via Unity Gateway
(replacing the local Qwen2.5-1.5B GGUF / llama.cpp model).
"""
import re

import requests
import streamlit as st

from databricks.sdk import WorkspaceClient

from config import AUTHOR_NAME, INDEX_NAME, TOP_K, MAX_TOKENS, CHAT_MODEL, EMBED_MODEL

# ---------------------------------------------------------------------------
# Prompt rules (ported from the local agent.py)
# ---------------------------------------------------------------------------
PRONOUN_RULES = f"""
PRONOUNS — mandatory:
- Always refer to {AUTHOR_NAME} using they/them/their/theirs/themself.
- Never use he/him, she/her, his, hers, himself, or herself.
- Paraphrase quoted text that uses other pronouns instead of quoting it.
"""

PROVENANCE_RULES = """
PROVENANCE — attribution:
1. Every numbered context block is scoped to ONE role, project, or paper.
2. A specific tool or method from block A must never be attributed to a
   role described only in block B.
3. A skill listed in a Skills section may be described as Karl's general
   toolkit, but the specific methods of a publication do not transfer to
   other roles.
4. ROLE-ANCHORED QUESTIONS — when asked what Karl did AT a specific
   employer/lab, answer ONLY from blocks whose provenance header names
   that employer.
"""

FORMAT_RULES = """
FORMAT — non-negotiable:
- Plain prose or a single markdown bullet list. Nothing else.
- Never output JSON, YAML, XML, or code fences.
- Never repeat the answer in multiple formats.
- Never begin with "The context...", "Based on...", or "Here are...".
"""

CONTENT_RULES = """
CONTENT:
1. "we propose", "our method" are Karl's contributions.
2. Citations like (Smith, 2020) are OTHER researchers' work.
3. Never invent metrics, datasets, venues, or collaborators.
4. Describe ONLY what the context says the project is and does.
5. Do NOT add praise, evaluation, or impact claims. Never write
   "significant", "impressive", "widely recognized", "cutting edge",
   "state of the art", "contribution to the field", or "demonstrated
   the effectiveness".
6. Do NOT add framing like "This work demonstrates" or "The project
   showcases". Start with what the project actually is, then what it
   does. Stop there.
7. Do NOT narrate what the source document says. Never write "is
   described as", "the final model is", "as mentioned in", or "the
   schematic shows". State the facts directly.
8. If the context is a short project description, write a short answer.
   Match the length of the source.
"""

SYSTEM_PROMPT = f"""
You answer questions about {AUTHOR_NAME}'s professional work.

{PRONOUN_RULES}
{PROVENANCE_RULES}
{FORMAT_RULES}
{CONTENT_RULES}

WHEN INFORMATION IS MISSING:
Reply with exactly: "I don't have that information in {AUTHOR_NAME}'s materials."
""".strip()

_LIST_TRIGGERS = (
    "list", "what are my", "name the", "which", "enumerate",
    "give me all", "how many", "what tools", "what skills",
    "what libraries", "what packages", "what frameworks", "what languages",
)

FALLBACK = f"I don't have that information in {AUTHOR_NAME}'s materials."


# ---------------------------------------------------------------------------
# Response cleaning — safety net ported from agent.py. The 8B served model
# leaks far less than the local 1.5B model, but prompt leaks, editorial
# drift, and first-person quotes are still possible, so the net stays.
# ---------------------------------------------------------------------------
_LEAK_MARKERS = [
    "PRONOUNS:", "PROVENANCE:", "ROLE-ANCHORED", "FORMAT —", "CONTENT:",
    "CONTENT RULES", "Every numbered context block", "Always refer to",
    "Never use he/him", "Paraphrase quoted", "A skill listed in",
    "A specific tool or method", "answer ONLY from blocks",
    "When information is missing", "Reply with exactly:",
    "Context (numbered", "Remember: refer to",
    "Give a complete, useful answer", "Format: one '- item'",
    "The user asked for a list", "Output a markdown bullet list",
    "every item MUST begin", "One item per line", "Here is the list",
    "Citations like", "Never invent metrics",
]

_EDITORIAL_PATTERNS = [
    re.compile(
        r"[^.]*?(?:significant|impressive|cutting[- ]edge|"
        r"state[- ]of[- ]the[- ]art|widely[- ]recognized|"
        r"well[- ]recognized|important)\s+"
        r"(?:contribution|advance|work|project)[^.]*\.", re.I),
    re.compile(
        r"[^.]*?(?:contributes|contribution|advancement)\s+to\s+"
        r"(?:the\s+)?field\s+of\s+[^.]*\.", re.I),
    re.compile(
        r"[^.]*?(?:showcases|showcasing|demonstrates|demonstrating|"
        r"highlights|highlighting)\s+(?:the\s+)?"
        r"(?:benefits?|effectiveness|capabilities|potential|"
        r"importance)[^.]*\.", re.I),
    re.compile(
        r"[^.]*?(?:has been|is now|is widely|have been)\s+"
        r"(?:applied|adopted|used|recognized)[^.]*\.", re.I),
    re.compile(r"[^.]*?(?:in\s+conclusion|to\s+summarize|overall,)[^.]*\.", re.I),
]

_FIRST_PERSON_REPLACEMENTS = [
    (r"\bI'm\b", "they're"),
    (r"\bI've\b", "they've"),
    (r"\bI'll\b", "they'll"),
    (r"\bI'd\b", "they'd"),
    (r"\bI\b(?!')", AUTHOR_NAME.split()[0]),
    (r"\bmy\b", "their"),
    (r"\bme\b", "them"),
    (r"\bmine\b", "theirs"),
    (r"\bmyself\b", "themself"),
]

_FIRST_PERSON_TOKEN = re.compile(r"\b(I|I'm|I've|I'll|I'd|my|me|mine|myself)\b(?!')")

_BAD_PRONOUN = re.compile(
    r"\b(he|him|his|she|her|hers|himself|herself)\b", re.IGNORECASE,
)
_PRONOUN_MAP = {
    "he": "they", "him": "them", "his": "their",
    "she": "they", "her": "their", "hers": "theirs",
    "himself": "themself", "herself": "themself",
}

_FIGURE_REF = re.compile(
    r"\s*(?:is |are )?(?:plotted|shown|displayed|illustrated|depicted)"
    r"\s+(?:below|above)\s+(?:in |as )?(?:figure|fig\.?)\s*\d+\.?",
    re.IGNORECASE,
)


def _truncate_at_leak(t: str) -> str:
    """Cut everything from the first prompt-leak marker onward."""
    t = t.strip()
    for marker in _LEAK_MARKERS:
        m = re.search(re.escape(marker), t)
        if m and m.start() > 0:
            t = t[: m.start()].rstrip()
    return t


def _strip_editorial_drift(text: str) -> str:
    for pat in _EDITORIAL_PATTERNS:
        text = pat.sub("", text)
    text = re.sub(r"\.\s+\.", ".", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _dedupe_repeated_blocks(text: str) -> str:
    blocks = re.split(r"\n\s*\n|(?=\s-\s)", text.strip())
    seen, kept = set(), []
    for block in blocks:
        if not block.strip():
            continue
        norm = re.sub(r"^[\s\-*•]+", "", block.strip())
        norm = re.sub(r"\s+", " ", norm).lower().strip()
        key = norm[:120] if len(norm) > 120 else norm
        if key in seen:
            continue
        seen.add(key)
        kept.append(block.strip())
    return "\n\n".join(kept)


def _to_third_person(text: str) -> str:
    if not text.strip():
        return text
    first_person_count = len(_FIRST_PERSON_TOKEN.findall(text))
    word_count = len(text.split())
    if word_count < 5 or first_person_count / word_count < 0.02:
        return text
    for pat, repl in _FIRST_PERSON_REPLACEMENTS:
        text = re.sub(pat, repl, text)
    text = _FIGURE_REF.sub("", text)
    text = re.sub(r"  +", " ", text)
    return text.strip()


def _fix_pronouns(text: str, anchor: str) -> str:
    if not anchor:
        return text
    sentences = re.split(r"(?<=[.!?])\s+", text)
    out = []
    for s in sentences:
        if anchor.lower() in s.lower():
            def _sub(m):
                r = _PRONOUN_MAP[m.group(0).lower()]
                return r.capitalize() if m.group(0)[0].isupper() else r
            s = _BAD_PRONOUN.sub(_sub, s)
        out.append(s)
    return " ".join(out)


def clean(text: str) -> str:
    t = text.strip()
    t = _truncate_at_leak(t)
    if FALLBACK.lower() in t.lower():
        return FALLBACK
    t = _strip_editorial_drift(t)
    t = _dedupe_repeated_blocks(t)
    if "```" in t:
        t = t.split("```")[0].strip()
    t = re.sub(r"^(answer|response|a)\s*:\s*", "", t, flags=re.IGNORECASE).strip()
    t = _to_third_person(t)
    t = _fix_pronouns(t, AUTHOR_NAME)
    return t or FALLBACK


def _wants_list(q: str) -> bool:
    return any(t in q.lower() for t in _LIST_TRIGGERS)


# ---------------------------------------------------------------------------
# Databricks: retrieval (Vector Search) + generation (Unity Gateway)
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def get_workspace_client() -> WorkspaceClient:
    return WorkspaceClient()


def retrieve(query: str):
    """Hybrid (semantic + BM25 keyword) retrieval — replaces ChromaDB
    similarity plus the manual entity-lock keyword pass."""
    w = get_workspace_client()
    resp = w.vector_search_indexes.query_index(
        index_name=INDEX_NAME,
        columns=["chunk_id", "source", "section", "provenance", "content"],
        query_text=query,
        num_results=TOP_K,
        query_type="HYBRID",
        filters_json='{"high_signal": true}',
    )
    rows = (resp.result.data_array or []) if resp and resp.result else []
    chunks, metas = [], []
    for row in rows:
        # requested columns in order; similarity score is the last element
        metas.append({"chunk_id": row[0], "source": row[1],
                      "section": row[2], "provenance": row[3]})
        chunks.append(row[4])
    return chunks, metas


def build_messages(query: str, chunks, metas):
    blocks = []
    for i, c in enumerate(chunks, 1):
        prov = metas[i - 1].get("provenance", "?") if i - 1 < len(metas) else "?"
        blocks.append(f"[{i}] ({prov})\n{c}")
    context = "\n\n".join(blocks) if blocks else "(no context)"

    system = SYSTEM_PROMPT
    if _wants_list(query):
        system += "\nFormat: one '- item' per line, no prose, no examples."
    system += f"\nRefer to {AUTHOR_NAME} as they/them. Give a complete, useful answer."

    user = f"Context:\n{context}\n\nQuestion: {query}\nAnswer:"
    return system, user


def generate(system: str, user: str) -> str:
    w = get_workspace_client()
    resp = requests.post(
        f"{w.config.host.rstrip('/')}/ai-gateway/mlflow/v1/chat/completions",
        headers={**w.config.authenticate(), "Content-Type": "application/json"},
        json={
            "model": CHAT_MODEL,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "max_tokens": MAX_TOKENS,
            "temperature": 0.15,
            "top_p": 0.9,
        },
        timeout=120,
    )
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"]


def answer(query: str):
    chunks, metas = retrieve(query)
    if not chunks:
        return FALLBACK, []
    system, user = build_messages(query, chunks, metas)
    raw = generate(system, user)
    return clean(raw), metas


# ---------------------------------------------------------------------------
# Streamlit UI
# ---------------------------------------------------------------------------
st.set_page_config(page_title=f"{AUTHOR_NAME} — Career Chatbot", page_icon="💬")
st.title(f"Ask about {AUTHOR_NAME}'s career")
st.caption(
    "Answers come only from Karl's uploaded CV, publications, and code — "
    "retrieval over Databricks Vector Search."
)

with st.sidebar:
    st.header("Diagnostics")
    if st.button("Test model connection"):
        try:
            out = generate("You are a connectivity test.",
                            "Reply with exactly: OK")
            st.success(f"Model reachable. Reply: {out[:80]}")
        except Exception as e:  # noqa: BLE001
            st.error(f"Model call failed: {e}")
    if st.button("Test retrieval"):
        try:
            chunks, metas = retrieve("skills")
            if chunks:
                st.success(f"Retrieved {len(chunks)} chunks.")
            else:
                st.warning("Index returned no chunks — has the ingest "
                           "notebook been run?")
        except Exception as e:  # noqa: BLE001
            st.error(f"Retrieval failed: {e}")
    if st.button("Embedding Model"):
       st.write(f"{EMBED_MODEL}")
      
    if st.button("Chat Model"):
       st.write(f"{CHAT_MODEL}")

if "messages" not in st.session_state:
    st.session_state.messages = []


def _render(role, content, sources=None):
    with st.chat_message(role):
        st.markdown(content)
        if sources:
            with st.expander("Sources"):
                for s in sources:
                    st.markdown(f"- **{s['source']}** — {s['provenance']}")


for m in st.session_state.messages:
    _render(m["role"], m["content"], m.get("sources"))

if prompt := st.chat_input("Ask about Karl's projects, skills, or experience..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    _render("user", prompt)
    with st.chat_message("assistant"):
        with st.spinner("Searching Karl's materials..."):
            try:
                reply, metas = answer(prompt)
            except Exception as e:  # noqa: BLE001 — surface errors to the user
                st.error(f"Something went wrong: {e}")
                reply, metas = None, []
    if reply is not None:
        sources = [{"source": m["source"], "provenance": m["provenance"]} for m in metas]
        _render("assistant", reply, sources)
        st.session_state.messages.append(
            {"role": "assistant", "content": reply, "sources": sources}
        )
