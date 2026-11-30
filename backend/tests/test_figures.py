"""Textbook figures: extraction, describing, indexing, and use in answers."""

from __future__ import annotations

import fitz
import pytest

from app.repositories import chunk_repository, document_repository
from app.repositories.notebook_repository import create_notebook
from app.services.figures import service as figures
from app.services.figures.extract import extract_figures


def _png(width: int, height: int) -> bytes:
    pix = fitz.Pixmap(fitz.csRGB, fitz.IRect(0, 0, width, height))
    pix.clear_with(180)
    return pix.tobytes("png")


@pytest.fixture()
def figure_pdf(tmp_path):
    """Page 1: cover image. Page 2: a captioned vector drawing, an uncaptioned
    image, and an icon. Pages 2-6 all carry the same logo."""
    doc = fitz.open()
    logo = _png(300, 200)
    cover = doc.new_page()
    cover.insert_image(fitz.Rect(100, 100, 400, 500), stream=_png(300, 400))
    for n in range(5):
        page = doc.new_page()
        page.insert_image(fitz.Rect(450, 20, 570, 100), stream=logo)
        if n == 0:
            page.insert_text((72, 120), "Figure 2.1 Supply and demand", fontsize=11)
            for i in range(6):  # a small chart below its caption
                page.draw_line((80, 140 + i * 20), (320, 150 + i * 20))
            page.draw_rect(fitz.Rect(72, 132, 330, 260))
            page.insert_image(fitz.Rect(72, 400, 372, 600), stream=_png(301, 201))
            page.insert_image(fitz.Rect(400, 400, 430, 430), stream=_png(31, 31))
    path = tmp_path / "figures.pdf"
    doc.save(str(path))
    return path


def test_extract_keeps_content_figures_and_drops_furniture(figure_pdf, tmp_path):
    found = extract_figures(figure_pdf, tmp_path / "out")
    assert [(f.page, f.caption) for f in found] == [(2, "Figure 2.1 Supply and demand"), (2, "")]
    assert all(f.path.is_file() and f.width > 100 for f in found)


class FakeVisionClient:
    """Calls arrive from several threads, so the reply depends on the image
    only: the plain grey picture is decoration, the drawn chart is content."""

    supports_images = True

    def describe_image(self, prompt, image, max_tokens=400):
        assert image[:2] == bytes([0xFF, 0xD8])  # a JPEG
        mostly_grey = fitz.Pixmap(image).color_topusage()[1][0] < 220
        return "Decorative image: a stock photo of a smiling woman in a wide hat." if mostly_grey else "A supply and demand chart with a zebra label."


def test_described_figures_become_searchable_chunks(figure_pdf, monkeypatch):
    # No embedding model in tests: keyword search must still find the figure.
    from app.services.embedding import sentence_transformer_embedder as emb
    monkeypatch.setattr(emb.SentenceTransformerEmbedder, "embed_texts",
                        lambda self, texts: (_ for _ in ()).throw(RuntimeError("no model")))

    nb = create_notebook("figures test")
    doc = document_repository.create_source_document(nb["id"], "figures.pdf", display_title="Economics")
    chunk_repository.insert_chunks(doc["id"], [{
        "chunk_index": 0, "text": "Markets clear where the curves cross.", "title": "Markets",
        "section_path": "2. Markets", "page_start": 2, "page_end": 2, "chunk_strategy": "toc",
    }])

    assert figures.extract_and_store(str(figure_pdf), nb["id"], doc["id"]) == 2
    assert figures.counts_by_document(nb["id"])[doc["id"]]["pending"] == 2

    tally = figures.describe_pending(doc["id"], client=FakeVisionClient())
    assert tally == {"done": 1, "skipped": 1, "failed": 0}
    assert figures.describe_pending(doc["id"], client=FakeVisionClient()) == {"done": 0, "skipped": 0, "failed": 0}

    hits = chunk_repository.search_chunks_fts(nb["id"], "zebra", document_ids=[doc["id"]])
    assert len(hits) == 1
    hit = hits[0]
    assert figures.is_figure_id(hit["id"]) and figures.read_image(hit["id"])
    # the figure sits in the section of the text on its page
    assert hit["section_path"] == "2. Markets" and hit["page_start"] == 2
    assert hit["text"].startswith("[Figure on page 2] Figure 2.1 Supply and demand")

    # deleting the document removes its figures; the files go at the next startup
    folder = figures._root() / doc["id"]
    document_repository.delete_document(doc["id"])
    assert not figures.has_figures(doc["id"])
    figures.prune_orphan_files()
    assert not folder.exists()


def test_generator_attaches_cited_figure_images(monkeypatch):
    from app.services.qa.agent_generator import AgentAnswerGenerator
    from app.services.qa.agent_planner import PlanResult
    from app.services.qa.tools import ToolResults
    from app.services.retrieval.base import RetrievedChunk

    monkeypatch.setattr(figures, "read_image", lambda figure_id: b"\xff\xd8jpeg")

    class Client:
        supports_images = True

        def __init__(self, reject_images=False):
            self.calls, self.reject_images = [], reject_images

        def complete_chat(self, messages, max_tokens=None):
            content = messages[1]["content"]
            self.calls.append(content)
            if self.reject_images and isinstance(content, list):
                raise RuntimeError("400 image input not supported")
            return "See the chart [S2]."

    tr = ToolResults()
    tr.chunks = [
        RetrievedChunk(chunk_id="c1", document_id="d1", text="Markets clear.", page_start=2, page_end=2),
        RetrievedChunk(chunk_id="fig-abc", document_id="d1", text="[Figure on page 2] A chart.", page_start=2, page_end=2),
    ]
    tr.chunk_citations = [{"chunk_id": "c1", "ref_label": "S1"}, {"chunk_id": "fig-abc", "ref_label": "S2"}]

    client = Client()
    answer, _ = AgentAnswerGenerator(client).generate("What does the chart show?", [], PlanResult(task="explain"), tr, {})
    assert answer == "See the chart [S2]."
    parts = client.calls[0]
    assert [p["type"] for p in parts] == ["text", "text", "image_url"]
    assert parts[1]["text"] == "Image of the figure cited as [S2]:"

    # an endpoint that rejects images still answers from the descriptions
    client = Client(reject_images=True)
    answer, _ = AgentAnswerGenerator(client).generate("What does the chart show?", [], PlanResult(task="explain"), tr, {})
    assert answer == "See the chart [S2]." and isinstance(client.calls[-1], str)
