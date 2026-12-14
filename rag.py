"""
RAG Assistant
A single-file Streamlit interface for chatting with Groq-hosted models,
with health checks, an ordered fallback chain, streaming responses,
multiple conversations, and optional document context from attachments.

Run:
    pip install --upgrade "streamlit>=1.50" groq
    streamlit run app.py

API key (never hard-code it):
    1. .streamlit/secrets.toml  ->  GROQ_API_KEY = "gsk_..."
    2. or environment variable  ->  export GROQ_API_KEY="gsk_..."
    3. or paste it into Settings at runtime

"""

from __future__ import annotations

import hashlib
import html
import io
import os
import time
import uuid
from datetime import datetime
from pathlib import Path

import docx
import streamlit as st
from groq import Groq
from pypdf import PdfReader

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

APP_NAME = "RAG Assistant"

# Preferred models, in default fallback order. Only those available on the
# account and passing a live probe become "ready".
MODELS_POOL = [
    "llama-3.3-70b-versatile",
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
    "llama-3.1-8b-instant",
    "gemma2-9b-it",
]

# Model ids containing these fragments are not chat models.
NON_CHAT_MARKERS = ("whisper", "tts", "guard", "playai", "orpheus", "distil")

SUPPORTED_UPLOAD_TYPES = ["pdf", "docx", "txt", "md", "csv", "json", "log", "py", "html", "xml"]
MAX_DOC_CONTEXT_CHARS = 24000

DEFAULT_SYSTEM_PROMPT = "You are a helpful assistant. Respond only in English."

STARTER_PROMPTS = [
    "Explain the difference between processes and threads",
    "Draft a polite follow-up email after a job interview",
    "Give me a study plan for learning SQL in four weeks",
    "Summarize how transformer models work, in plain language",
]

# Theme colours set from code so the app stays a single file. A
# .streamlit/config.toml, if present, can still override these.
try:
    from streamlit import config as _st_config

    for _opt, _val in {
        "theme.base": "light",
        "theme.primaryColor": "#4F8B57",
        "theme.backgroundColor": "#F0EFE0",
        "theme.secondaryBackgroundColor": "#B8DDBB",
        "theme.textColor": "#284D2E",
    }.items():
        if _st_config.get_option(_opt) in (None, ""):
            _st_config.set_option(_opt, _val)
except Exception:
    pass

st.set_page_config(
    page_title=APP_NAME,
    page_icon=None,
    layout="centered",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Design system
#   Cream    #F0EFE0  main background (70%)
#   Pale green #B8DDBB secondary surfaces (20%)
#   Leaf green #4F8B57 interactive accents (10%)
#   Forest green #284D2E text and highlights
# Type: IBM Plex Sans for interface and prose, IBM Plex Mono for model ids
# and code only.
# ---------------------------------------------------------------------------

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Sans:wght@400;500;600&display=swap');

:root {
  --paper: #F0EFE0;
  --sky: #B8DDBB;
  --accent: #72A879;
  --green: #4F8B57;
  --green-light: #DCEED9;
  --forest: #356B3D;
  --panel: #F0EFE0;
  --ink: #284D2E;
  --muted: #4F8B57;
  --line: #B8DDBB;
  --ready: #356B3D;
  --fault: #FFB4AB;
  --idle: #B8DDBB;
  --sans: 'IBM Plex Sans', system-ui, -apple-system, 'Segoe UI', sans-serif;
  --mono: 'IBM Plex Mono', ui-monospace, 'SFMono-Regular', Menlo, monospace;
  --app-gradient: radial-gradient(circle at 16% 8%, rgba(178, 224, 178, 0.34), transparent 32%),
                  radial-gradient(circle at 88% 82%, rgba(125, 190, 145, 0.22), transparent 28%),
                  linear-gradient(135deg, #F0EFE0 0%, #F4F6E8 58%, #DDEFD9 100%);
  --sidebar-gradient: linear-gradient(155deg, #B6DCB5 0%, #C8E7C3 42%, #D7EBCD 72%, #E4F0D8 100%);
}

/* Base ------------------------------------------------------------------ */
.stApp, [data-testid="stAppViewContainer"] {
  background: var(--app-gradient);
  background-attachment: fixed;
  color: var(--ink);
}
.stApp p, .stApp li, .stApp label, .stApp h1, .stApp h2, .stApp h3,
.stApp h4, .stApp input, .stApp textarea, .stApp td, .stApp th {
  font-family: var(--sans);
  color: var(--ink);
}
.stApp p, .stApp li { font-size: 15px; line-height: 1.62; }
.stApp code, .stApp pre, .stApp pre code { font-family: var(--mono) !important; }
.stApp :not(pre) > code {
  background: var(--sky);
  color: var(--ink);
  padding: 1px 5px;
  border-radius: 4px;
  font-size: 0.88em;
}
.stApp pre {
  background: var(--sky) !important;
  color: var(--ink) !important;
  border: 1px solid var(--accent);
  border-radius: 8px;
}

/* Chrome ---------------------------------------------------------------- */
#MainMenu, footer, [data-testid="stAppDeployButton"], [data-testid="stDecoration"] {
  display: none !important;
}
header[data-testid="stHeader"] { background: transparent; }
.block-container { padding-top: 2.2rem; padding-bottom: 7rem; max-width: 780px; }

/* Sidebar --------------------------------------------------------------- */
section[data-testid="stSidebar"] {
  background: var(--sidebar-gradient);
  border-right: 1px solid var(--sky);
}
section[data-testid="stSidebar"] .block-container { padding-top: 1.2rem; }
section[data-testid="stSidebar"] p,
section[data-testid="stSidebar"] li,
section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] h1,
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3,
section[data-testid="stSidebar"] h4 { color: var(--ink); }
.side-brand { display: flex; align-items: baseline; gap: 8px; margin: 0 0 2px 0; }
.side-brand .name {
  font-family: var(--sans); font-weight: 600; font-size: 17px;
  color: var(--ink); letter-spacing: -0.01em;
}
.side-brand .ver { font-family: var(--mono); font-size: 11px; color: var(--muted); }
.side-sub { font-size: 13px; color: var(--muted); margin: 0 0 14px 0; }
.side-heading {
  font-family: var(--sans); font-size: 13px; font-weight: 600;
  color: var(--muted); margin: 18px 0 8px 0;
}

/* Buttons --------------------------------------------------------------- */
.stButton > button, .stDownloadButton > button {
  font-family: var(--sans);
  font-weight: 500;
  border-radius: 8px;
  border: 1px solid var(--green-light);
  background: var(--panel);
  color: var(--ink);
  transition: border-color .15s ease, background .15s ease;
}
.stButton > button p, .stDownloadButton > button p { font-size: 14px; }
.stButton > button:hover, .stDownloadButton > button:hover {
  border-color: var(--green);
  color: var(--ink);
  background: var(--panel);
}
.stButton > button[kind="primary"] {
  background: var(--green);
  border-color: var(--green);
}
.stButton > button[kind="primary"] p { color: var(--paper); }
.stButton > button[kind="primary"]:hover { background: var(--green); border-color: var(--green); }
.stButton > button:focus-visible, .stDownloadButton > button:focus-visible {
  outline: 2px solid var(--green); outline-offset: 2px;
}

/* Conversation list: left aligned, quiet until active */
.st-key-convo_list .stButton > button {
  justify-content: flex-start;
  text-align: left;
  border-color: transparent;
  background: transparent;
  padding: 6px 10px;
  min-height: 0;
}
.st-key-convo_list .stButton > button p {
  white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
  font-weight: 400; color: var(--ink);
}
.st-key-convo_list .stButton > button:hover { background: var(--green-light); border-color: transparent; }
.st-key-convo_list .stButton > button[kind="primary"] {
  background: var(--green);
  border-color: transparent;
}
.st-key-convo_list .stButton > button[kind="primary"] p { color: var(--paper); font-weight: 600; }
.st-key-convo_list [data-testid="stHorizontalBlock"] { gap: 4px; align-items: center; }
.st-key-convo_list [data-testid="stPopover"] > button {
  min-height: 34px;
  padding: 4px;
  color: var(--ink);
  border-color: transparent;
  background: transparent;
}
.st-key-convo_list [data-testid="stPopover"] > button:hover {
  color: var(--ink);
  border-color: var(--green-light);
  background: var(--green-light);
}

/* Inputs ---------------------------------------------------------------- */
.stTextInput input, .stTextArea textarea, [data-baseweb="select"] > div {
  background: var(--panel) !important;
  border-color: var(--sky) !important;
  color: var(--ink) !important;
  font-family: var(--sans);
}
.stMultiSelect [data-baseweb="tag"],
[data-testid="stMultiSelectTagsContainer"] > span > span {
  background-color: var(--sky) !important;
  border: 1px solid var(--accent) !important;
}
.stMultiSelect [data-baseweb="tag"] span, .stMultiSelect [data-baseweb="tag"] svg,
[data-testid="stMultiSelectTagsContainer"] > span > span *,
[data-testid="stMultiSelectTagsContainer"] > span > span {
  color: var(--ink) !important; fill: var(--ink) !important;
  font-family: var(--mono); font-size: 12px;
}
[data-testid="stExpander"] details {
  border: 1px solid var(--sky); border-radius: 8px; background: var(--panel);
}
[data-testid="stPopoverBody"] {
  background: var(--panel);
  color: var(--ink);
}
[data-testid="stPopoverBody"] p,
[data-testid="stPopoverBody"] label,
[data-testid="stPopoverBody"] h1,
[data-testid="stPopoverBody"] h2,
[data-testid="stPopoverBody"] h3 { color: var(--ink); }

/* Model status --------------------------------------------------------- */
.model-list { list-style: none; margin: 0; padding: 0; }
.model-list li {
  display: grid;
  grid-template-columns: 10px 1fr auto;
  align-items: center;
  gap: 8px;
  padding: 5px 0;
  border-bottom: 1px solid var(--sky);
  margin: 0;
}
.model-list li:last-child { border-bottom: none; }
.model-list .id {
  font-family: var(--mono); font-size: 12px; color: var(--ink);
  overflow: hidden; text-overflow: ellipsis; white-space: nowrap;
}
.model-list .val { font-family: var(--sans); font-size: 12px; color: var(--muted); }
.dot { width: 8px; height: 8px; border-radius: 50%; display: inline-block; }
.dot.ready { background: var(--ready); box-shadow: 0 0 0 3px var(--accent); }
.dot.failed { background: var(--fault); }
.dot.skipped { background: var(--idle); }
.check-time { font-size: 12px; color: var(--muted); margin-top: 6px; }

/* Fallback chain: genuinely ordered, so it is numbered */
.chain { counter-reset: step; list-style: none; margin: 4px 0 0 0; padding: 0; }
.chain li {
  counter-increment: step;
  display: flex; align-items: center; gap: 10px;
  padding: 4px 0; margin: 0;
  font-family: var(--mono); font-size: 12px; color: var(--ink);
}
.chain li::before {
  content: counter(step);
  font-family: var(--sans); font-size: 11px; font-weight: 600;
  width: 20px; height: 20px; border-radius: 50%;
  display: inline-flex; align-items: center; justify-content: center;
  background: var(--sky); color: var(--ink); flex: none;
}
.chain li:first-child::before { background: var(--forest); color: var(--paper); }

/* Conversation header -------------------------------------------------- */
.convo-head {
  display: flex; justify-content: space-between; align-items: flex-end;
  gap: 16px; padding-bottom: 14px; margin-bottom: 8px;
  border-bottom: 1px solid var(--sky);
}
.convo-head h1 {
  font-family: var(--sans) !important; font-size: 22px !important; font-weight: 600 !important;
  letter-spacing: -0.015em; margin: 0 !important; padding: 0 !important; color: var(--ink);
  overflow: hidden; text-overflow: ellipsis; white-space: nowrap;
}
.convo-head .meta { font-size: 13px; color: var(--forest); white-space: nowrap; }
.convo-head .meta code { font-size: 12px; }

/* Empty state ---------------------------------------------------------- */
.empty { padding: 56px 0 20px 0; }
.empty h2 {
  font-family: var(--sans) !important; font-size: 34px !important; font-weight: 600 !important;
  letter-spacing: -0.025em; line-height: 1.15; margin: 0 0 12px 0 !important; padding: 0 !important;
  color: var(--ink); max-width: 560px;
}
.empty p { color: var(--muted) !important; max-width: 560px; margin: 0 0 26px 0; }
.st-key-starters .stButton > button {
  background: var(--green-light);
  border-color: var(--green-light);
  justify-content: flex-start; text-align: left;
  min-height: 64px; padding: 12px 14px; align-items: flex-start;
}
.st-key-starters .stButton > button:hover { background: #C5E2C2; border-color: var(--green); }
.st-key-starters .stButton > button p { color: var(--ink); }
.st-key-starters .stButton > button p,
.st-key-starters .stButton > button div {
  font-weight: 400; line-height: 1.45; white-space: normal !important;
  overflow: visible !important; text-overflow: clip !important;
}

/* Messages ------------------------------------------------------------- */
[data-testid="stChatMessage"] {
  background: transparent;
  padding: 14px 4px;
  gap: 14px;
}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
  background: var(--green-light);
  border: 1px solid var(--green);
  border-radius: 10px;
  padding: 12px 16px;
  margin: 10px 0;
}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) p,
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) .turn-role,
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) .turn-meta {
  color: var(--ink);
}
[data-testid="stChatMessageAvatarUser"],
[data-testid="stChatMessageAvatarAssistant"],
[data-testid="stChatMessageAvatarCustom"] {
  display: none !important;
}
.turn-role {
  font-size: 11px;
  font-weight: 600;
  text-transform: uppercase;
  letter-spacing: 0.04em;
  color: var(--forest);
  margin-bottom: 4px;
}
.turn-meta {
  font-size: 12px; color: var(--forest); margin-top: 6px;
}
.turn-meta code { font-size: 11.5px; }
.turn-meta .warn { color: var(--fault); }

/* Chat input ----------------------------------------------------------- */
[data-testid="stBottom"] > div, [data-testid="stBottomBlockContainer"] { background: transparent; }
[data-testid="stChatInput"] {
  background: var(--panel);
  border: 1px solid var(--green-light);
  border-radius: 12px;
}
[data-testid="stChatInput"]:focus-within { border-color: var(--green); }
[data-testid="stChatInput"] textarea { color: var(--ink) !important; font-family: var(--sans); font-size: 15px; }
[data-testid="stChatInputSubmitButton"] { color: var(--green); }

/* Alerts --------------------------------------------------------------- */
[data-testid="stAlert"] { border-radius: 8px; }

@media (prefers-reduced-motion: reduce) {
  * { transition: none !important; animation: none !important; }
}
@media (max-width: 640px) {
  .empty h2 { font-size: 26px !important; }
  .convo-head { flex-direction: column; align-items: flex-start; }
}
</style>
"""

st.markdown(CSS, unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------


def new_conversation() -> str:
    cid = uuid.uuid4().hex[:10]
    st.session_state.convos[cid] = {
        "title": "New conversation",
        "messages": [],
        "created": datetime.now().isoformat(timespec="seconds"),
    }
    st.session_state.active_id = cid
    return cid


def init_state() -> None:
    ss = st.session_state
    ss.setdefault("convos", {})
    ss.setdefault("active_id", None)
    ss.setdefault("model_status", {})
    ss.setdefault("checked_at", None)
    ss.setdefault("fallback_order", [])
    ss.setdefault("system_prompt", DEFAULT_SYSTEM_PROMPT)
    ss.setdefault("temperature", 0.7)
    ss.setdefault("max_tokens", 1024)
    ss.setdefault("context_window", 30)
    ss.setdefault("probe_all", False)
    ss.setdefault("api_key_input", "")
    ss.setdefault("doc_cache", {})
    ss.setdefault("uploaded_docs", [])
    ss.setdefault("use_docs_context", True)
    for key in (
        "openai_api_key_input",
        "doc_convert_format",
        "convo_export_format",
        "generated_document",
        "generated_image",
        "doc_uploader",
    ):
        ss.pop(key, None)
    if not ss.convos or ss.active_id not in ss.convos:
        new_conversation()


def active_convo() -> dict:
    return st.session_state.convos[st.session_state.active_id]


def ready_models() -> list[str]:
    return [m for m, s in st.session_state.model_status.items() if s["state"] == "ready"]


init_state()

# ---------------------------------------------------------------------------
# Groq client
# ---------------------------------------------------------------------------


def resolve_api_key() -> tuple[str | None, str]:
    """Return (key, source). Secrets first, then environment, then Settings."""
    try:
        key = st.secrets.get("GROQ_API_KEY")
        if key:
            return key, "secrets"
    except Exception:
        pass
    key = os.environ.get("GROQ_API_KEY")
    if key:
        return key, "environment"
    key = st.session_state.api_key_input.strip()
    if key:
        return key, "settings"
    return None, "missing"


@st.cache_resource(show_spinner=False)
def get_client(api_key: str) -> Groq:
    return Groq(api_key=api_key)


def short_error(exc: Exception, limit: int = 140) -> str:
    text = " ".join(str(exc).split())
    return text if len(text) <= limit else text[: limit - 1] + "..."


def check_models(client: Groq) -> None:
    """Probe the candidate models and record which ones respond."""
    ss = st.session_state
    status: dict[str, dict] = {}
    try:
        available = {m.id for m in client.models.list(timeout=120.0).data}
    except Exception as exc:
        ss.model_status = {}
        ss.checked_at = datetime.now().strftime("%H:%M:%S")
        ss.check_error = short_error(exc)
        return
    ss.check_error = None

    candidates = list(MODELS_POOL)
    if ss.probe_all:
        extras = sorted(
            m for m in available
            if m not in candidates and not any(k in m.lower() for k in NON_CHAT_MARKERS)
        )
        candidates += extras

    for model in candidates:
        if model not in available:
            status[model] = {"state": "skipped", "detail": "Not offered on this account"}
            continue
        t0 = time.perf_counter()
        try:
            test = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": "Reply OK"}],
                max_tokens=10,
            )
            ms = int((time.perf_counter() - t0) * 1000)
            if test.choices:
                status[model] = {"state": "ready", "ms": ms}
            else:
                status[model] = {"state": "failed", "detail": "Empty response"}
        except Exception as exc:
            status[model] = {"state": "failed", "detail": short_error(exc)}

    ss.model_status = status
    ss.checked_at = datetime.now().strftime("%H:%M:%S")
    ready = [m for m in candidates if status.get(m, {}).get("state") == "ready"]
    kept = [m for m in ss.fallback_order if m in ready]
    ss.fallback_order = kept + [m for m in ready if m not in kept]


# ---------------------------------------------------------------------------
# Generation
# ---------------------------------------------------------------------------


def extract_usage(chunk) -> dict | None:
    usage = getattr(chunk, "usage", None)
    if usage is None:
        xg = getattr(chunk, "x_groq", None)
        if xg is None:
            xg = (getattr(chunk, "model_extra", None) or {}).get("x_groq")
        if xg is not None:
            usage = xg.get("usage") if isinstance(xg, dict) else getattr(xg, "usage", None)
    if usage is None:
        return None
    if isinstance(usage, dict):
        return usage
    if hasattr(usage, "model_dump"):
        return usage.model_dump()
    return None


def stream_with_fallback(client: Groq, models: list[str], messages: list[dict], meta: dict):
    """Yield text from the first model that works, falling back down the chain.

    A model that fails before producing any text is skipped. A model that fails
    mid-answer keeps its partial answer and the turn is marked interrupted.
    """
    ss = st.session_state
    meta["fallbacks"] = []
    for model in models:
        started = False
        t0 = time.perf_counter()
        try:
            stream = client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=ss.temperature,
                max_tokens=ss.max_tokens,
                stream=True,
            )
            for chunk in stream:
                usage = extract_usage(chunk)
                if usage:
                    meta["usage"] = usage
                if not chunk.choices:
                    continue
                delta = chunk.choices[0].delta.content
                if delta:
                    if not started:
                        meta["ttft"] = time.perf_counter() - t0
                        started = True
                    yield delta
            meta["model"] = model
            meta["latency"] = time.perf_counter() - t0
            return
        except Exception as exc:
            if started:
                meta["model"] = model
                meta["latency"] = time.perf_counter() - t0
                meta["interrupted"] = short_error(exc)
                return
            meta["fallbacks"].append({"model": model, "error": short_error(exc)})
    raise RuntimeError("Every model in the fallback order failed.")


def build_document_context(docs: list[dict]) -> str:
    """Format extracted text from uploaded documents within the context budget."""
    if not docs:
        return ""
    sections: list[str] = []
    remaining = MAX_DOC_CONTEXT_CHARS
    for doc in docs:
        text = (doc.get("text") or "").strip()
        if not text:
            continue
        header = f"[Document: {doc['name']}]\n"
        if len(header) >= remaining:
            break
        take = text[: remaining - len(header)]
        if len(take) < len(text):
            take += "\n[...truncated...]"
        sections.append(header + take)
        remaining -= len(header) + len(take) + 2
        if remaining <= 0:
            break
    return "\n\n".join(sections)


def build_api_messages(history: list[dict]) -> list[dict]:
    ss = st.session_state
    trimmed = [{"role": m["role"], "content": m["content"]} for m in history][-ss.context_window:]
    while trimmed and trimmed[0]["role"] != "user":
        trimmed.pop(0)
    api_messages = [{"role": "system", "content": ss.system_prompt}] + trimmed
    if ss.get("use_docs_context", True):
        doc_context = build_document_context(ss.get("uploaded_docs", []))
        if doc_context:
            latest_user_message = next(
                (message for message in reversed(trimmed) if message["role"] == "user"),
                None,
            )
            if latest_user_message is not None:
                latest_user_message["content"] += (
                    "\n\nUse the extracted text from my attached file(s) below to answer my request. "
                    "You can read the provided text; do not ask me to paste it unless the relevant "
                    "content is missing.\n\n"
                    f"{doc_context}"
                )
    return api_messages


def meta_html(meta: dict) -> str:
    parts = []
    if meta.get("model"):
        line = f"Answered by <code>{html.escape(meta['model'])}</code>"
        if meta.get("latency") is not None:
            line += f" in {meta['latency']:.2f} s"
        usage = meta.get("usage") or {}
        total = usage.get("total_tokens")
        if total:
            line += f", {total:,} tokens"
        parts.append(line)
    for fb in meta.get("fallbacks", []):
        parts.append(
            f"Skipped <code>{html.escape(fb['model'])}</code>: {html.escape(fb['error'])}"
        )
    if meta.get("interrupted"):
        parts.append(
            f'<span class="warn">Stopped early: {html.escape(meta["interrupted"])}</span>'
        )
    if not parts:
        return ""
    return '<div class="turn-meta">' + "<br>".join(parts) + "</div>"


def run_generation(client: Groq) -> None:
    ss = st.session_state
    convo = active_convo()
    models = [m for m in ss.fallback_order if m in ready_models()] or ready_models()
    api_messages = build_api_messages(convo["messages"])
    meta: dict = {}

    with st.chat_message("assistant"):
        st.markdown('<div class="turn-role">Assistant</div>', unsafe_allow_html=True)
        placeholder = st.empty()
        chunks: list[str] = []
        try:
            # Stream via st.empty() instead of st.write_stream() because
            # write_stream() runs dataframe_util.is_dataframe_like(), which
            # imports pandas and triggers blocked-DLL errors under Windows
            # Application Control.
            for delta in stream_with_fallback(client, models, api_messages, meta):
                chunks.append(delta)
                placeholder.markdown("".join(chunks))
        except Exception as exc:
            placeholder.empty()
            tried = ", ".join(fb["model"] for fb in meta.get("fallbacks", [])) or "none"
            st.error(
                f"No response. {short_error(exc)} Models tried: {tried}. "
                "Open Settings, select Check models, then select Retry response."
            )
            return
        text = "".join(chunks)
        if not text.strip():
            text = "_The model returned an empty response._"
        placeholder.markdown(text)
        st.markdown(meta_html(meta), unsafe_allow_html=True)

    convo["messages"].append({"role": "assistant", "content": text, "meta": meta})
    st.rerun()


# ---------------------------------------------------------------------------
# Callbacks
# ---------------------------------------------------------------------------


def cb_new_chat() -> None:
    current = active_convo()
    if current["messages"]:
        new_conversation()


def cb_select(cid: str) -> None:
    st.session_state.active_id = cid


def cb_delete_conversation(cid: str) -> None:
    ss = st.session_state
    ss.convos.pop(cid, None)
    if cid != ss.active_id:
        return
    if ss.convos:
        ss.active_id = max(ss.convos, key=lambda k: ss.convos[k]["created"])
    else:
        new_conversation()


def cb_queue_prompt(text: str) -> None:
    st.session_state.queued_prompt = text


def cb_regenerate() -> None:
    msgs = active_convo()["messages"]
    if msgs and msgs[-1]["role"] == "assistant":
        msgs.pop()
    st.session_state.regen = True


def cb_reset_prompt() -> None:
    st.session_state.system_prompt = DEFAULT_SYSTEM_PROMPT


# ---------------------------------------------------------------------------
# Uploaded documents
# ---------------------------------------------------------------------------

def extract_document_text(filename: str, raw: bytes) -> tuple[str, str | None]:
    """Extract plain text from uploaded PDF, DOCX, or text-based files."""
    ext = Path(filename).suffix.lower()
    if ext == ".pdf":
        try:
            reader = PdfReader(io.BytesIO(raw))
            pages = [(page.extract_text() or "").strip() for page in reader.pages]
            text = "\n\n".join(p for p in pages if p)
            if not text:
                return "", "No extractable text found (PDF may be scanned or image-only)."
            return text, None
        except Exception as exc:
            return "", f"Could not read PDF: {short_error(exc)}"

    if ext == ".docx":
        try:
            document = docx.Document(io.BytesIO(raw))
            parts: list[str] = [p.text.strip() for p in document.paragraphs if p.text.strip()]
            for table in document.tables:
                for row in table.rows:
                    cells = [c.text.strip().replace("\n", " ") for c in row.cells]
                    if any(cells):
                        parts.append(" | ".join(cells))
            text = "\n\n".join(parts)
            if not text:
                return "", "The DOCX file has no extractable text."
            return text, None
        except Exception as exc:
            return "", f"Could not read DOCX: {short_error(exc)}"

    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("utf-8", errors="replace")
    return text, (None if text.strip() else "The uploaded file is empty.")


# ---------------------------------------------------------------------------
# Startup: resolve key, auto-check models once
# ---------------------------------------------------------------------------

api_key, key_source = resolve_api_key()
client = get_client(api_key) if api_key else None

if client and st.session_state.checked_at is None:
    with st.spinner("Checking which models respond..."):
        check_models(client)

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

with st.sidebar:
    st.markdown(
        '<div class="side-brand"><span class="name">RAG Assistant</span></div>',
        unsafe_allow_html=True,
    )

    st.button("New chat", type="primary", width="stretch", on_click=cb_new_chat)
    st.markdown('<div class="side-heading">Chats</div>', unsafe_allow_html=True)
    with st.container(key="convo_list"):
        ordered = sorted(
            st.session_state.convos.items(), key=lambda kv: kv[1]["created"], reverse=True
        )
        for cid, convo in ordered:
            chat_col, options_col = st.columns([0.84, 0.16])
            with chat_col:
                st.button(
                    convo["title"],
                    key=f"convo_{cid}",
                    type="primary" if cid == st.session_state.active_id else "secondary",
                    width="stretch",
                    on_click=cb_select,
                    args=(cid,),
                )
            with options_col:
                with st.popover("⋮", key=f"chat_options_{cid}", help="Chat options", width="stretch"):
                    st.button(
                        "Delete chat",
                        key=f"delete_convo_{cid}",
                        on_click=cb_delete_conversation,
                        args=(cid,),
                        width="stretch",
                    )
                    st.divider()
                    with st.form(key=f"rename_form_{cid}"):
                        new_title = st.text_input(
                            "Chat name",
                            value=convo["title"],
                            key=f"rename_convo_{cid}",
                        )
                        rename_submitted = st.form_submit_button("Rename", width="stretch")
                    if rename_submitted:
                        new_title = new_title.strip()
                        if not new_title:
                            st.error("Chat name cannot be empty.")
                        else:
                            convo["title"] = new_title
                            st.rerun()

with st.container(key="topbar"):
    _, settings_col = st.columns([9, 1])
    with settings_col:
        with st.popover("Settings"):
            st.markdown('<div class="side-heading">Connection</div>', unsafe_allow_html=True)
            if key_source in ("secrets", "environment"):
                st.caption(f"Groq key loaded from {key_source}.")
            else:
                st.text_input(
                    "Groq API key",
                    key="api_key_input",
                    type="password",
                    placeholder="gsk_...",
                    help="Kept in this browser session. For deployment, use .streamlit/secrets.toml.",
                )
                if key_source == "missing":
                    st.caption("Add a key to load models.")

            st.markdown('<div class="side-heading">Models</div>', unsafe_allow_html=True)
            st.toggle(
                "Probe every chat model",
                key="probe_all",
                help="Checks all chat models on the account and may take longer.",
            )
            if st.button("Check models", width="stretch", disabled=client is None):
                with st.spinner("Checking which models respond..."):
                    check_models(client)
                st.rerun()

            if st.session_state.get("check_error"):
                st.error(f"Could not list models: {st.session_state.check_error}")

            model_status = st.session_state.model_status
            if model_status:
                rows = []
                for model, result in model_status.items():
                    if result["state"] == "ready":
                        value = f"{result['ms']} ms"
                    elif result["state"] == "failed":
                        value = "Failed"
                    else:
                        value = "Unavailable"
                    title = html.escape(result.get("detail", "Responding"), quote=True)
                    rows.append(
                        f'<li title="{title}"><span class="dot {result["state"]}"></span>'
                        f'<span class="id">{html.escape(model)}</span>'
                        f'<span class="val">{value}</span></li>'
                    )
                st.markdown(f'<ul class="model-list">{"".join(rows)}</ul>', unsafe_allow_html=True)
                st.markdown(
                    f'<div class="check-time">Checked at {st.session_state.checked_at}.</div>',
                    unsafe_allow_html=True,
                )

            available_models = ready_models()
            if available_models:
                st.session_state.fallback_order = [
                    model for model in st.session_state.fallback_order
                    if model in available_models
                ]
                st.multiselect(
                    "Fallback order",
                    options=available_models,
                    key="fallback_order",
                    help="If the first model fails, the next selected model is tried.",
                )
                chain = st.session_state.fallback_order or available_models
                st.markdown(
                    '<ol class="chain">'
                    + "".join(f"<li>{html.escape(model)}</li>" for model in chain)
                    + "</ol>",
                    unsafe_allow_html=True,
                )

            st.markdown('<div class="side-heading">Response</div>', unsafe_allow_html=True)
            st.text_area("System instructions", key="system_prompt", height=100)
            st.button("Restore default instructions", on_click=cb_reset_prompt, width="stretch")
            st.slider("Creativity", 0.0, 1.5, step=0.05, key="temperature")
            st.slider("Maximum response length", 128, 8192, step=128, key="max_tokens")
            st.slider("Messages kept in context", 4, 60, step=2, key="context_window")
            st.toggle("Use attached files in chat", key="use_docs_context")

# ---------------------------------------------------------------------------
# Main column
# ---------------------------------------------------------------------------

convo = active_convo()
messages = convo["messages"]
ready = ready_models()

if messages:
    count = sum(1 for m in messages if m["role"] == "user")
    st.markdown(
        f'<div class="convo-head"><h1>{html.escape(convo["title"])}</h1>'
        f'<div class="meta">{count} prompt{"s" if count != 1 else ""}</div></div>',
        unsafe_allow_html=True,
    )
else:
    st.markdown(
        '<div class="empty"><h2>What can I help with?</h2>'
        "<p>Ask a question, explore an idea, or attach a supported file with the + beside the message box.</p></div>",
        unsafe_allow_html=True,
    )
    with st.container(key="starters"):
        cols = st.columns(2)
        for i, text in enumerate(STARTER_PROMPTS):
            with cols[i % 2]:
                st.button(
                    text,
                    key=f"starter_{i}",
                    width="stretch",
                    on_click=cb_queue_prompt,
                    args=(text,),
                    disabled=not ready,
                )

if not api_key:
    st.info("Add your Groq API key in Settings to begin.")
elif not ready:
    st.warning(
        "No model is ready. "
        + (f"Listing models failed: {st.session_state.check_error} " if st.session_state.get("check_error") else "")
        + "Check the API key and network connection, then select Check models in Settings."
    )

# History
for m in messages:
    with st.chat_message(m["role"]):
        role_label = "You" if m["role"] == "user" else "Assistant"
        st.markdown(f'<div class="turn-role">{role_label}</div>', unsafe_allow_html=True)
        st.markdown(m["content"])
        if m["role"] == "assistant" and m.get("meta"):
            st.markdown(meta_html(m["meta"]), unsafe_allow_html=True)

# Retry or regenerate the last turn
if messages and ready:
    label = "Regenerate response" if messages[-1]["role"] == "assistant" else "Retry response"
    left, _ = st.columns([1, 3])
    with left:
        st.button(label, on_click=cb_regenerate, width="stretch")

chat_submission = st.chat_input(
    "Message the model" if ready else "Load a model to start chatting",
    disabled=not ready,
    accept_file="multiple",
    file_type=SUPPORTED_UPLOAD_TYPES,
)
attached_files = []
if isinstance(chat_submission, str):
    prompt = chat_submission
elif chat_submission is not None:
    prompt = chat_submission.text
    attached_files = chat_submission.files
else:
    prompt = None

queued = st.session_state.pop("queued_prompt", None)
prompt = prompt or queued

if attached_files:
    uploaded_docs = st.session_state.uploaded_docs
    known_keys = {document.get("cache_key") for document in uploaded_docs}
    attached_names = []
    unreadable = []
    for uploaded_file in attached_files:
        raw = uploaded_file.getvalue()
        cache_key = f"{uploaded_file.name}:{len(raw)}:{hashlib.sha1(raw).hexdigest()}"
        if cache_key not in st.session_state.doc_cache:
            extracted_text, err = extract_document_text(uploaded_file.name, raw)
            st.session_state.doc_cache[cache_key] = {
                "cache_key": cache_key,
                "name": uploaded_file.name,
                "size": len(raw),
                "text": extracted_text,
                "error": err,
            }
        document = st.session_state.doc_cache[cache_key]
        document.setdefault("cache_key", cache_key)
        if cache_key not in known_keys:
            uploaded_docs.append(document)
            known_keys.add(cache_key)
        attached_names.append(uploaded_file.name)
        if document["error"]:
            unreadable.append(f"{uploaded_file.name}: {document['error']}")
    st.session_state.uploaded_docs = uploaded_docs

    filenames = ", ".join(attached_names)
    prompt = (
        f"{prompt.strip()}\n\nAttached files: {filenames}"
        if prompt and prompt.strip()
        else f"Please review the attached file(s): {filenames}"
    )
    if unreadable:
        st.warning("Some attached files could not be read: " + " ".join(unreadable))

if prompt and client and ready:
    prompt = prompt.strip()
    if prompt:
        if not messages:
            convo["title"] = (prompt[:46] + "...") if len(prompt) > 48 else prompt
        messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown('<div class="turn-role">You</div>', unsafe_allow_html=True)
            st.markdown(prompt)
        run_generation(client)
elif st.session_state.pop("regen", False) and client and ready:
    if messages and messages[-1]["role"] == "user":
        run_generation(client)