"""Application configuration loaded from environment variables.

All config values have sensible local-first defaults.
Remote services (LLM, etc.) must be explicitly enabled.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

from .env_file import ENV_PATH, user_data_dir

# Auto-load .env (dev: backend/.env; frozen: %APPDATA%/Folio/.env)
if ENV_PATH.exists():
    from dotenv import load_dotenv
    load_dotenv(ENV_PATH)


_FROZEN = getattr(sys, "frozen", False)

if _FROZEN:
    # PyInstaller bundle: data lives in a stable per-user directory, not next to
    # the (possibly read-only or replaced) executable.
    _PROJECT_ROOT = user_data_dir()
    # The embedding model is bundled into the app, so never reach out to
    # HuggingFace for it — offline installs must work. Force HF libs offline.
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_HUB_OFFLINE"] = "1"
else:
    # Dev: anchored to this file's location on disk (repo root).
    _PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent

_DEFAULT_LOCAL_DATA = _PROJECT_ROOT / "local-data"


def _default_embedding_model() -> str:
    """Bundled local model path when frozen, the HF repo id in dev."""
    if _FROZEN:
        return str(Path(getattr(sys, "_MEIPASS", "")) / "embedding_model")
    return "BAAI/bge-small-en-v1.5"


@dataclass
class AppConfig:
    """Centralised application configuration.

    Defaults:
      - SQLite for metadata store
      - SQLite (sqlite-vec) for dense vector storage
      - Local sentence-transformers embedding
      - Remote LLM disabled by default

    Override via environment variables or .env file.
    """

    # -- Local data directory -----------------------------------------------
    local_data_dir: str = field(
        default_factory=lambda: os.getenv(
            "LOCAL_DATA_DIR", str(_DEFAULT_LOCAL_DATA)
        )
    )

    # -- Database -----------------------------------------------------------
    database_url: str = field(
        default_factory=lambda: os.getenv(
            "DATABASE_URL",
            f"sqlite:///{os.getenv('LOCAL_DATA_DIR', str(_DEFAULT_LOCAL_DATA))}/rag_companion.db"
        )
    )

    # -- Embedding ----------------------------------------------------------
    embedding_model: str = field(
        default_factory=lambda: os.getenv(
            "EMBEDDING_MODEL", _default_embedding_model()
        )
    )
    embedding_device: str = field(
        default_factory=lambda: os.getenv(
            "EMBEDDING_DEVICE", "cpu"
        )
    )

    # -- Reranker (opt-in) -------------------------------------------------
    rerank_enabled: bool = field(
        default_factory=lambda: os.getenv("RERANK_ENABLED", "false").lower() == "true"
    )
    # Eval-only: force reranking for every planner task (instead of the
    # task-conditional set). Lets Phase 1 of the retrieval roadmap measure
    # always-on reranking without changing production behavior.
    rerank_force_all: bool = field(
        default_factory=lambda: os.getenv("RERANK_FORCE_ALL", "false").lower() == "true"
    )
    rerank_top_n: int = field(
        default_factory=lambda: int(os.getenv("RERANK_TOP_N", "20"))
    )
    rerank_concurrency: int = field(
        default_factory=lambda: int(os.getenv("RERANK_CONCURRENCY", "10"))
    )
    rerank_max_doc_chars: int = field(
        default_factory=lambda: int(os.getenv("RERANK_MAX_DOC_CHARS", "2000"))
    )

    # -- Retrieval profile --------------------------------------------------
    retrieval_profile: str = field(
        default_factory=lambda: os.getenv("RETRIEVAL_PROFILE", "baseline")
    )

    chunking_llm_toc_filter: bool = field(
        default_factory=lambda: os.getenv("CHUNKING_LLM_TOC_FILTER", "true").lower() == "true"
    )

    # -- Hierarchical overview index (roadmap Phase 3) ----------------------
    # Feature-flagged two-level summary hierarchy above the raw chunks.
    # Defaults off until the evaluation gate passes (see
    # .scratch/retrieval-quality-roadmap/issues/07-phase3-hierarchical-overview-index.md).
    hierarchical_overview_enabled: bool = field(
        default_factory=lambda: os.getenv("HIERARCHICAL_OVERVIEW_ENABLED", "false").lower() == "true"
    )
    # Summary reader: whole-source overviews are answered FROM the stored
    # document/section summaries (written at import from the full text), with
    # raw passages as citable excerpts. Requires the hierarchy flag above and a
    # built hierarchy; otherwise the 6/4 route answers. Default off.
    overview_summary_reader: bool = field(
        default_factory=lambda: os.getenv("OVERVIEW_SUMMARY_READER", "false").lower() == "true"
    )

    # -- Textbook figures ---------------------------------------------------
    # Import extracts each figure, has the vision model describe it, and
    # indexes the description; answers can then show the figure. Off by
    # default: it costs LLM calls and needs a model that accepts images.
    figure_import_enabled: bool = field(
        default_factory=lambda: os.getenv("FIGURE_IMPORT_ENABLED", "false").lower() == "true"
    )

    # -- Long-term memory ---------------------------------------------------
    # Off: nothing is recorded and nothing is used (no study-record block, no
    # reminders, no "remember this" proposals).
    memory_enabled: bool = field(
        default_factory=lambda: os.getenv("MEMORY_ENABLED", "true").lower() == "true"
    )

    # -- Corrective retry (agentic round 2) ---------------------------------
    # When the exact-term guard rejects round 1 as off-topic, retry once with
    # the user's literal question, keyword-only, before refusing. Zero extra
    # LLM calls. On by default (owner's call, 2026-11-26); not yet measured
    # on the retrieval eval. Set ASK_CORRECTIVE_RETRY=false to disable.
    ask_corrective_retry: bool = field(
        default_factory=lambda: os.getenv("ASK_CORRECTIVE_RETRY", "true").lower() == "true"
    )
    # ReAct evidence loop (agentic-study-companion issue 05): the model sees
    # each tool result and picks the next tool, up to 8 steps. On since the
    # PRD eval gates passed (2026-11-28). Set ASK_REACT_ENABLED=false to fall
    # back to plan-and-execute.
    ask_react_enabled: bool = field(
        default_factory=lambda: os.getenv("ASK_REACT_ENABLED", "true").lower() == "true"
    )

    # -- BM25x Keyword Search -----------------------------------------------
    # Default off: ImprovedFTS5 is the deterministic, reproducible default.
    # BM25x is opt-in and requires a separately installed `bm25x` wheel
    # (see ADR 0001 — its Rust source is not vendored).
    bm25x_enabled: bool = field(
        default_factory=lambda: os.getenv("BM25X_ENABLED", "false").lower() == "true"
    )
    bm25x_index_dir: str = field(
        default_factory=lambda: os.getenv(
            "BM25X_INDEX_DIR",
            f"{os.getenv('LOCAL_DATA_DIR', str(_DEFAULT_LOCAL_DATA))}/bm25x_data"
        )
    )
    bm25x_method: str = field(
        default_factory=lambda: os.getenv("BM25X_METHOD", "lucene")
    )
    bm25x_k1: float = field(
        default_factory=lambda: float(os.getenv("BM25X_K1", "1.5"))
    )
    bm25x_b: float = field(
        default_factory=lambda: float(os.getenv("BM25X_B", "0.75"))
    )
    bm25x_max_n: int = field(
        default_factory=lambda: int(os.getenv("BM25X_MAX_N", "2"))
    )


# Singleton config instance
config = AppConfig()
