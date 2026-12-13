"""Career RAG chatbot — public-facing version.

Frontend: Streamlit (hosted outside Databricks, e.g. Streamlit Community
Cloud — no Databricks login required by visitors).
Retrieval: Databricks Vector Search, hybrid semantic + keyword mode
(replacing ChromaDB and the manual entity-lock keyword pass).
Generation: system.ai chat models via Unity Gateway.

Authentication: OAuth M2M client credentials for the `career-rag-public`
service principal — read-only access, configured for Streamlit secrets.
"""
import re
import time
import traceback

import requests
import streamlit as st

from config import (AUTHOR_NAME, INDEX_NAME, TOP_K, MAX_TOKENS, CHAT_MODEL,
                   MAX_QUESTION_CHARS, SESSION_MAX_QUESTIONS,
                   GLOBAL_MAX_PER_MINUTE)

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
1. Every numbered context block is scoped to ONE role, project, paper, or education.
2. A specific tool or method from block A must never be attributed to a
   role described only in block B.
3. A skill listed in a Skills section may be described as Karl's general
   toolkit.
4. ROLE-ANCHORED QUESTIONS — when asked what Karl did AT a specific
   employer/lab, answer ONLY from blocks whose provenance header names
   that employer.
5. Education questions about the provenance of a degree should include the
   awarding institution, and the year the degree was conferred. General questions
   about 'degrees' (ex: 'when did Karl get their degrees') should be answered
   by listing all of Karl's degrees from their resume.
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
You answer questions about {AUTHOR_NAME}'s professional work, projects, and education.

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
# Databricks backend — M2M OAuth (career-rag-public service principal).
# Credentials come from Streamlit secrets on hosted Streamlit, or from
# DATABRICKS_HOST / DATABRICKS_CLIENT_ID / DATABRICKS_CLIENT_SECRET env
# vars for local runs. Never hardcode them here.
# ---------------------------------------------------------------------------
def _credentials():
    try:
        sec = st.secrets["databricks"]
        return sec["host"], sec["client_id"], sec["client_secret"]
    except Exception:  # no secrets file → local env vars
        import os
        return (
            os.environ["DATABRICKS_HOST"],
            os.environ["DATABRICKS_CLIENT_ID"],
            os.environ["DATABRICKS_CLIENT_SECRET"],
        )


class M2MBackend:
    """Client-credentials token holder with expiry-based refresh."""

    def __init__(self):
        host, client_id, client_secret = _credentials()
        self.host = host.rstrip("/")
        self.client_id = client_id
        self.client_secret = client_secret
        self._token = None
        self._expires_at = 0.0

    def _mint(self):
        resp = requests.post(
            f"{self.host}/oidc/v1/token",
            data={
                "grant_type": "client_credentials",
                "client_id": self.client_id,
                "client_secret": self.client_secret,
                "scope": "all-apis",  # required even for unrestricted secrets
            },
            timeout=30,
        )
        resp.raise_for_status()
        body = resp.json()
        self._token = body["access_token"]
        self._expires_at = time.time() + float(body.get("expires_in", 3600))
        return self._token

    def token(self):
        if self._token is None or time.time() >= self._expires_at - 60:
            return self._mint()
        return self._token

    def auth_header(self):
        return {"Authorization": f"Bearer {self.token()}"}


@st.cache_resource(show_spinner=False)
def get_backend() -> M2MBackend:
    return M2MBackend()


def retrieve(query: str):
    """Hybrid (semantic + BM25 keyword) retrieval — replaces ChromaDB
    similarity plus the manual entity-lock keyword pass."""
    backend = get_backend()
    resp = requests.post(
        f"{backend.host}/api/2.0/vector-search/indexes/{INDEX_NAME}/query",
        headers=backend.auth_header(),
        json={
            "query_text": query,
            "num_results": TOP_K,
            "query_type": "HYBRID",
            "columns": ["chunk_id", "source", "section", "provenance", "content"],
            "filters_json": '{"high_signal": true}',
        },
        timeout=60,
    )
    resp.raise_for_status()
    rows = (resp.json().get("result") or {}).get("data_array") or []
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
    backend = get_backend()
    resp = requests.post(
        f"{backend.host}/ai-gateway/mlflow/v1/chat/completions",
        headers={**backend.auth_header(), "Content-Type": "application/json"},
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
    content = resp.json()["choices"][0]["message"]["content"]
    # Reasoning models (e.g. qwen35) return message.content as a LIST of
    # parts — join only the text parts; reasoning parts are internal.
    if isinstance(content, list):
        return " ".join(
            part.get("text", "") for part in content if part.get("type") == "text"
        ).strip()
    return content


def answer(query: str):
    chunks, metas = retrieve(query)
    if not chunks:
        return FALLBACK, []
    system, user = build_messages(query, chunks, metas)
    raw = generate(system, user)
    return clean(raw), metas


# ---------------------------------------------------------------------------
# Public-exposure hardening — rate limits + question cap.
# Every visitor shares the career-rag-public SP's quota, so the app
# defends itself. The global window is per app process: Streamlit
# Community Cloud may run several replicas, each bounding its own traffic.
# ---------------------------------------------------------------------------
GENERIC_ERROR = ("Sorry — something went wrong on my end. "
                 "Please try again in a moment.")


@st.cache_resource(show_spinner=False)
def _rate_state():
    return {"global": []}


def _check_rate_limit():
    """Return a friendly limit message, or None if the question is allowed."""
    now = time.time()
    state = _rate_state()
    state["global"] = [ts for ts in state["global"] if now - ts < 60]
    if len(state["global"]) >= GLOBAL_MAX_PER_MINUTE:
        return "The chatbot is busy right now — please try again in a minute."
    sess = st.session_state
    sess["n_questions"] = sess.get("n_questions", 0) + 1
    if sess["n_questions"] > SESSION_MAX_QUESTIONS:
        return ("You've reached this session's question limit "
                f"({SESSION_MAX_QUESTIONS}). Refresh the page to start over.")
    state["global"].append(now)
    return None


# ---------------------------------------------------------------------------
# Streamlit UI
# ---------------------------------------------------------------------------
st.set_page_config(page_title=f"{AUTHOR_NAME} — Career Chatbot", page_icon="💬")
st.title(f"Ask about {AUTHOR_NAME}'s career")
st.caption(
    "Answers based on Karl's uploaded CV, publications, portfolio, and education."
)

with st.sidebar:
    st.header("About")
    st.markdown(
        f"**{AUTHOR_NAME} — Career Chatbot**\n\n"
        "Ask about Karl's projects, skills, education, and experience. Answers come "
        "only from their uploaded CV, publications, and project write-ups for "
        "grounded retrieval, no guessing."
    )
    st.markdown("---")
    st.caption(f"Questions are capped at {MAX_QUESTION_CHARS} characters.")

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
    prompt = prompt.strip()
    st.session_state.messages.append({"role": "user", "content": prompt})
    _render("user", prompt)

    if len(prompt) > MAX_QUESTION_CHARS:
        reply, metas = (
            f"Please keep questions under {MAX_QUESTION_CHARS} characters.", []
        )
    elif (limit := _check_rate_limit()) is not None:
        reply, metas = limit, []
    else:
        with st.chat_message("assistant"):
            with st.spinner("Searching Karl's materials..."):
                try:
                    reply, metas = answer(prompt)
                except Exception:  # noqa: BLE001 — details go to logs, never the UI
                    traceback.print_exc()  # server/app log only
                    reply, metas = GENERIC_ERROR, []
    if reply is not None:
        sources = [{"source": m["source"], "provenance": m["provenance"]} for m in metas]
        _render("assistant", reply, sources)
        st.session_state.messages.append(
            {"role": "assistant", "content": reply, "sources": sources}
        )
