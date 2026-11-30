"""Textbook figures: store them at import, describe them in the background,
index each description as a chunk so retrieval can find the figure.

A figure row and its chunk share one id ("fig-..."), so a citation's chunk_id
is enough to tell that it points at a figure and to load the image.
"""

from __future__ import annotations

import json
import logging
import shutil
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from ...core.config import config
from ...db.session import get_connection
from ...repositories import chunk_repository, document_repository
from ..retrieval.base import FIGURE_ID_PREFIX, is_figure_chunk
from .extract import extract_figures

logger = logging.getLogger(__name__)

DESCRIBE_WORKERS = 4
INDEX_BATCH = 16

SKIP_WORD = "SKIP"
DESCRIBE_PROMPT = (
    "This image was cut out of a book or article that a student is studying.{caption}\n"
    "First decide whether it carries subject content.\n"
    f"Reply with only `{SKIP_WORD}: <reason in two or three words>` when it is one of:\n"
    "- an advertisement, a logo or publisher's mark, a book cover or title page;\n"
    "- a generic stock or mood photo: people or objects that merely decorate a topic and "
    "could be swapped for another picture without losing any information;\n"
    "- a box of plain running prose, with no table, diagram, notation or picture in it;\n"
    "- an ornament, a page fragment or a mostly blank area.\n"
    "Never skip charts, graphs, diagrams, tables, maps, music notation, code, formulas, "
    "screenshots, artworks, manuscripts and historical documents, scientific or documentary "
    "photographs (specimens, anatomy, instruments, named people, places, events), or "
    "illustrations that belong to a story.\n"
    "Otherwise describe it for a search index so a student's question can find it: what kind "
    "of figure it is, what it shows, and every piece of text, label, number or "
    "musical/technical detail you can read. Do not guess beyond what is visible. "
    "At most 120 words."
)

_running: set[str] = set()
_running_lock = threading.Lock()


is_figure_id = is_figure_chunk


def _root() -> Path:
    return Path(config.local_data_dir) / "figures"


# -- storage ---------------------------------------------------------------

def get_figure(figure_id: str) -> dict[str, Any] | None:
    row = get_connection().execute("SELECT * FROM figures WHERE id = ?", (figure_id,)).fetchone()
    return dict(row) if row else None


def read_image(figure_id: str) -> bytes | None:
    fig = get_figure(figure_id)
    if not fig:
        return None
    try:
        return Path(fig["file_path"]).read_bytes()
    except OSError:
        return None


def counts_by_document(notebook_id: str) -> dict[str, dict[str, int]]:
    """{document_id: {"total", "done", "skipped", "pending", "failed"}}."""
    out: dict[str, dict[str, int]] = {}
    rows = get_connection().execute(
        "SELECT document_id, status, COUNT(*) AS n FROM figures WHERE notebook_id = ? GROUP BY 1, 2",
        (notebook_id,),
    ).fetchall()
    for row in rows:
        c = out.setdefault(row["document_id"], {"total": 0, "done": 0, "skipped": 0, "pending": 0, "failed": 0})
        c[row["status"]] = row["n"]
        c["total"] += row["n"]
    return out


def has_figures(document_id: str) -> bool:
    return get_connection().execute(
        "SELECT 1 FROM figures WHERE document_id = ? LIMIT 1", (document_id,)
    ).fetchone() is not None


def prune_orphan_files() -> None:
    """Remove image folders of documents that no longer have figure rows
    (deleted or re-imported documents and notebooks)."""
    root = _root()
    if not root.is_dir():
        return
    live = {r[0] for r in get_connection().execute("SELECT DISTINCT document_id FROM figures").fetchall()}
    for folder in root.iterdir():
        if folder.is_dir() and folder.name not in live:
            shutil.rmtree(folder, ignore_errors=True)


def is_running(document_id: str) -> bool:
    with _running_lock:
        return document_id in _running


def set_note(document_id: str, note: str) -> None:
    """Why a source has no figures ("PDF only", "scanned PDF", "none found"), or ""."""
    conn = get_connection()
    conn.execute("UPDATE source_documents SET figures_note = ? WHERE id = ?", (note, document_id))
    conn.commit()


def _identity(figures) -> list[tuple[int, str, int]]:
    """What makes a figure the same figure across imports: its page, its
    caption, and its position among the figures sharing both."""
    seen: dict[tuple[int, str], int] = {}
    out = []
    for page, caption in figures:
        n = seen.get((page, caption), 0)
        seen[(page, caption)] = n + 1
        out.append((page, caption, n))
    return out


def reset(document_id: str) -> dict[tuple[int, str, int], str]:
    """Forget a document's figures (rows, search entries, image files) so they
    can be imported afresh. Returns their ids by identity: an answer saved
    earlier cites a figure by id, so the same figure must get its id back."""
    from ..index.sqlite_vec_store import SqliteVecStore
    from ..retrieval.keyword_backend import get_keyword_backend

    conn = get_connection()
    rows = conn.execute(
        "SELECT id, page, caption FROM figures WHERE document_id = ? ORDER BY page, rowid", (document_id,)
    ).fetchall()
    if not rows:
        return {}
    ids = [r["id"] for r in rows]
    old_ids = dict(zip(_identity((r["page"], r["caption"]) for r in rows), ids, strict=True))
    SqliteVecStore().delete_by_document_id(document_id, chunk_strategy="figure")
    try:
        get_keyword_backend().delete_chunks(ids)
    except Exception as exc:  # noqa: BLE001
        logger.debug("BM25x removal of figures skipped or failed: %s", exc)
    conn.execute("DELETE FROM chunks WHERE document_id = ? AND chunk_strategy = 'figure'", (document_id,))
    conn.execute("DELETE FROM figures WHERE document_id = ?", (document_id,))
    conn.commit()
    shutil.rmtree(_root() / document_id, ignore_errors=True)
    return old_ids


# -- import ----------------------------------------------------------------

def extract_and_store(
    pdf_path: str, notebook_id: str, document_id: str, old_ids: dict[tuple[int, str, int], str] | None = None,
) -> int:
    """Render the PDF's figures and record them as pending. Returns the count.
    `old_ids` (from reset) gives a figure imported before the id it had."""
    figures = extract_figures(pdf_path, _root() / document_id)
    old_ids = old_ids or {}
    conn = get_connection()
    conn.executemany(
        "INSERT INTO figures (id, notebook_id, document_id, page, caption, file_path, width, height)"
        " VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        [(old_ids.get(key) or FIGURE_ID_PREFIX + uuid.uuid4().hex, notebook_id, document_id, f.page, f.caption,
          str(f.path), f.width, f.height)
         for f, key in zip(figures, _identity((f.page, f.caption) for f in figures), strict=True)],
    )
    conn.commit()
    return len(figures)


# -- describe + index --------------------------------------------------------

def _describe(client, fig: dict[str, Any]) -> tuple[str, str]:
    """(status, description) for one figure."""
    caption = f' Its caption reads: "{fig["caption"]}"' if fig.get("caption") else ""
    try:
        text = client.describe_image(
            DESCRIBE_PROMPT.format(caption=caption), Path(fig["file_path"]).read_bytes()
        ).strip()
    except Exception as exc:  # noqa: BLE001 — one bad figure must not stop the rest
        logger.warning("Figure %s could not be described: %s", fig["id"], exc)
        return "failed", ""
    if not text:
        return "failed", ""
    if text.lstrip("`*").upper().startswith((SKIP_WORD, "DECORATIVE")):
        return "skipped", text[:80]   # the reason, kept for inspection
    return "done", text


def figure_chunk_text(fig: dict[str, Any], description: str) -> str:
    head = f"[Figure on page {fig['page']}]"
    if fig.get("caption"):
        head += f" {fig['caption']}"
    return f"{head}\n{description}"


def _index(document: dict[str, Any], described: list[tuple[dict[str, Any], str]]) -> None:
    """Add described figures to the chunk table and both search indexes, the
    same way import indexes text chunks."""
    from ..embedding.bge_tokenizer import truncate_to_budget
    from ..embedding.sentence_transformer_embedder import SentenceTransformerEmbedder
    from ..index.sqlite_vec_store import SqliteVecStore
    from ..ingestion.index_text import build_index_text
    from ..retrieval.keyword_backend import get_keyword_backend

    doc_id = document["id"]
    conn = get_connection()
    next_index = conn.execute(
        "SELECT COALESCE(MAX(chunk_index), -1) + 1 FROM chunks WHERE document_id = ?", (doc_id,)
    ).fetchone()[0]

    chunk_dicts, indexed_texts = [], []
    for offset, (fig, description) in enumerate(described):
        # A figure belongs to the section of the text on its page.
        neighbour = conn.execute(
            "SELECT title, section_path FROM chunks WHERE document_id = ? AND chunk_strategy != 'figure'"
            " AND page_start <= ? AND page_end >= ? ORDER BY chunk_index LIMIT 1",
            (doc_id, fig["page"], fig["page"]),
        ).fetchone()
        section_path = neighbour["section_path"] if neighbour else ""
        text = figure_chunk_text(fig, description)
        built = build_index_text(document.get("display_title", ""), section_path, text)
        indexed_texts.append(truncate_to_budget(built.indexed_text)[0])
        chunk_dicts.append({
            "id": fig["id"],
            "chunk_index": next_index + offset,
            "text": text,
            "title": neighbour["title"] if neighbour else "",
            "section_path": section_path,
            "page_start": fig["page"],
            "page_end": fig["page"],
            "chunk_strategy": "figure",
            "metadata_json": json.dumps({"figure": True, "caption": fig.get("caption", "")}),
            "context_prefix": built.context_prefix,
            "context_mode": built.context_mode,
        })
    chunk_repository.insert_chunks(doc_id, chunk_dicts)

    try:
        dense = SqliteVecStore()
        vectors = SentenceTransformerEmbedder().embed_texts(indexed_texts)
        dense.ensure_collection(len(vectors[0]))
        dense.upsert_chunks([{
            "chunk_id": c["id"], "document_id": doc_id, "notebook_id": document["notebook_id"],
            "title": c["title"], "section_path": c["section_path"],
            "page_start": c["page_start"], "page_end": c["page_end"],
            "chunk_strategy": "figure", "source_type": "pdf",
        } for c in chunk_dicts], vectors)
    except Exception as exc:  # noqa: BLE001 — keyword search still finds the figure
        logger.warning("Dense indexing of figures failed for %s: %s", doc_id, exc)
    try:
        get_keyword_backend().index_chunks([{
            "chunk_id": c["id"], "document_id": doc_id, "text": c["text"], "title": c["title"],
            "section_path": c["section_path"], "page_start": c["page_start"],
            "page_end": c["page_end"], "indexed_text": idx,
        } for c, idx in zip(chunk_dicts, indexed_texts, strict=True)])
    except Exception as exc:  # noqa: BLE001
        logger.debug("BM25x sync of figures skipped or failed: %s", exc)


def describe_pending(document_id: str, client=None) -> dict[str, int]:
    """Describe and index every pending figure of a document. Safe to call
    again after an interruption: finished figures are not redone."""
    if client is None:
        from ..llm.client import create_llm_client
        client = create_llm_client()
    tally = {"done": 0, "skipped": 0, "failed": 0}
    document = document_repository.get_document(document_id)
    conn = get_connection()
    pending = [dict(r) for r in conn.execute(
        "SELECT * FROM figures WHERE document_id = ? AND status = 'pending' ORDER BY page, rowid",
        (document_id,),
    ).fetchall()]
    if not document or not pending:
        return tally
    if not hasattr(client, "describe_image"):
        logger.warning("The configured LLM client cannot read images; figures of %s stay pending.", document_id)
        return tally

    with ThreadPoolExecutor(DESCRIBE_WORKERS) as pool:
        for start in range(0, len(pending), INDEX_BATCH):
            batch = pending[start:start + INDEX_BATCH]
            results = list(pool.map(lambda f: _describe(client, f), batch))
            described = [(f, text) for f, (status, text) in zip(batch, results, strict=True) if status == "done"]
            if described:
                _index(document, described)
            for fig, (status, text) in zip(batch, results, strict=True):
                conn.execute("UPDATE figures SET status = ?, description = ? WHERE id = ?", (status, text, fig["id"]))
                tally[status] += 1
            conn.commit()
    return tally


def start_describing(document_id: str) -> None:
    """Describe a document's pending figures on a background thread."""
    with _running_lock:
        if document_id in _running:
            return
        _running.add(document_id)

    def run() -> None:
        try:
            tally = describe_pending(document_id)
            logger.info("Figures for %s: %s", document_id, tally)
        except Exception as exc:  # noqa: BLE001
            logger.error("Describing figures for %s failed: %s", document_id, exc, exc_info=True)
        finally:
            with _running_lock:
                _running.discard(document_id)

    threading.Thread(target=run, name=f"figures-{document_id[:8]}", daemon=True).start()


def resume_all() -> None:
    """On startup: tidy files, and pick up figures a previous run left pending."""
    prune_orphan_files()
    if not config.figure_import_enabled:
        return
    for row in get_connection().execute(
        "SELECT DISTINCT document_id FROM figures WHERE status = 'pending'"
    ).fetchall():
        start_describing(row[0])
