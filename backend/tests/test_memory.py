"""Long-term memory: study record, entries, and how the ask pipeline uses them."""

from __future__ import annotations

import sqlite3
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from app.core.config import config
from app.db.schema import create_tables
from app.main import app
from app.repositories.artifact_repository import create_artifact
from app.repositories.notebook_repository import create_notebook
from app.repositories.review_item_repository import upsert_review_item
from app.services import memory
from app.services.qa.agent_planner import PlanResult
from app.services.qa.evidence_evaluator import EvidenceEval
from app.services.qa.tools import ToolResults
from app.services.retrieval.base import RetrievedChunk

SECTION = "Part 2 > Chapter 9: Heaps > 9.1 The heap property"


@pytest.fixture
def nb():
    conn = sqlite3.connect(":memory:", check_same_thread=False)
    conn.row_factory = sqlite3.Row
    create_tables(conn)
    with (
        patch("app.repositories.notebook_repository.get_connection", return_value=conn),
        patch("app.repositories.artifact_repository.get_connection", return_value=conn),
        patch("app.repositories.review_item_repository.get_connection", return_value=conn),
        patch("app.repositories.document_repository.get_connection", return_value=conn),
        patch("app.db.session.get_connection", return_value=conn),
        patch.object(config, "memory_enabled", True),
    ):
        notebook = create_notebook("Memory")
        notebook["quiz"] = create_artifact(
            notebook_id=notebook["id"], kind="quiz", title="Quiz", content={"questions": []},
            source_document_ids=["d1"], params={},
        )["id"]
        yield notebook
    conn.close()


def answer_quiz(nb, index=0, wrong=True, section=SECTION):
    return upsert_review_item(
        notebook_id=nb["id"], artifact_id=nb["quiz"], item_type="quiz_question", item_index=index,
        prompt="Which key is at the root of a min-heap?", answer="A. The smallest",
        last_user_answer="A. The smallest" if not wrong else "B. The largest",
        source_document_id="d1", section_path=section,
        is_mistake=wrong, is_corrected=not wrong,
    )


def make_pipeline(answer="A heap keeps its largest item on top [S1].", section=SECTION):
    from app.routers.ask_router import AgenticAskPipeline

    chunk = RetrievedChunk(
        chunk_id="c1", document_id="d1", text="heap text", title="t", section_path=section,
        page_start=1, page_end=1,
    )
    results = ToolResults()
    results.chunks = [chunk]
    results.chunk_citations = [{
        "chunk_id": "c1", "document_id": "d1", "section_path": section, "ref_label": "S1",
        "page_start": 1, "page_end": 1, "text_snippet": "heap text",
    }]
    pipeline = object.__new__(AgenticAskPipeline)
    pipeline._llm = MagicMock()
    pipeline._planner = MagicMock()
    pipeline._tools = MagicMock()
    pipeline._evaluator = MagicMock()
    pipeline._generator = MagicMock()
    pipeline._planner.plan.return_value = PlanResult(task="explain_concept", tool_calls=[])
    pipeline._tools.execute.return_value = results
    pipeline._evaluator.evaluate.return_value = EvidenceEval(status="proceed", reason="ok")
    pipeline._generator.generate.return_value = (answer, results.chunk_citations)
    return pipeline


def ask(pipeline, nb, query="What is the heap property?"):
    with patch.object(config, "ask_react_enabled", False):
        return pipeline.answer(
            notebook_id=nb["id"], query=query, document_ids=["d1"], top_k=5, history=[],
        )


def test_sections_match_when_equal_or_nested():
    assert memory.same_section("A > B", "A > B")
    assert memory.same_section("A > B", "A > B > C")
    assert memory.same_section("A > B > C", "A > B")
    assert not memory.same_section("A > B", "A > C")
    assert not memory.same_section("A > B", "A > Bx")
    assert not memory.same_section("", "A")


def test_wrong_quiz_answer_brings_a_reminder_until_it_is_corrected(nb):
    answer_quiz(nb, wrong=True)

    result = ask(make_pipeline(), nb)

    assert result.memory_reminders == [{"document_id": "d1", "section_path": SECTION, "mistakes": 1}]
    pipeline = make_pipeline()
    ask(pipeline, nb)
    block = pipeline._generator.generate.call_args.kwargs["memory_block"]
    assert "not book content" in block and SECTION in block
    # the model sees what was asked, what the user chose and what was right
    assert "Which key is at the root of a min-heap? | The user chose: B. The largest | Correct: A. The smallest" in block

    answer_quiz(nb, wrong=False)  # the same question, answered right later
    pipeline = make_pipeline()
    assert ask(pipeline, nb).memory_reminders == []
    assert pipeline._generator.generate.call_args.kwargs["memory_block"] == ""

    answer_quiz(nb, wrong=True)  # and wrong again
    assert len(ask(make_pipeline(), nb).memory_reminders) == 1


def test_a_mistake_elsewhere_or_an_uncited_passage_brings_no_reminder(nb):
    answer_quiz(nb, wrong=True, section="Part 2 > Chapter 10: Graphs")
    assert ask(make_pipeline(), nb).memory_reminders == []

    answer_quiz(nb, index=1, wrong=True)  # a mistake in the retrieved section, but the answer cites nothing
    assert ask(make_pipeline(answer="A heap keeps its largest item on top."), nb).memory_reminders == []


def test_questions_count_toward_the_sections_their_answers_cite(nb):
    ask(make_pipeline(), nb)
    ask(make_pipeline(), nb)
    ask(make_pipeline(answer="No citation here."), nb)
    answer_quiz(nb, wrong=True, section="Part 2 > Chapter 10: Graphs")

    record = memory.study_record(nb["id"])

    # most in need of review first: the section with a mistake
    assert [(r["section_path"], r["ask_count"], r["mistakes"]) for r in record] == [
        ("Part 2 > Chapter 10: Graphs", 0, 1),
        (SECTION, 2, 0),
    ]


def test_switch_off_neither_uses_nor_records(nb):
    answer_quiz(nb, wrong=True)
    memory.save_entry("The user is a beginner.")
    pipeline = make_pipeline()
    with patch.object(config, "memory_enabled", False):
        result = ask(pipeline, nb)
        ask(pipeline, nb, query="Remember that I am a beginner")

    assert result.memory_reminders == []
    assert pipeline._generator.generate.call_args.kwargs["memory_block"] == ""
    assert memory.study_record(nb["id"])[0]["ask_count"] == 0
    pipeline._llm.complete_chat.assert_not_called()


def test_prompt_block_holds_entries_and_stays_short(nb):
    assert memory.prompt_block(nb["id"], []) == ""
    for i in range(40):
        memory.save_entry(f"The user likes long detailed answers with many examples number {i}.")

    block = memory.prompt_block(nb["id"], [])

    assert "The user likes" in block
    assert len(block.split()) <= memory.MAX_BLOCK_WORDS + 40  # the entries plus the fixed heading


def test_remember_request_is_proposed_not_stored(nb):
    pipeline = make_pipeline()
    pipeline._llm.complete_chat.return_value = "The user is a beginner."

    result = ask(pipeline, nb, query="Remember that I am a beginner")

    assert result.agent_status == "memory_proposal"
    assert result.memory_proposal == "The user is a beginner."
    assert memory.list_entries() == []
    pipeline._planner.plan.assert_not_called()


def test_a_question_is_not_taken_for_a_remember_request(nb):
    pipeline = make_pipeline()
    assert ask(pipeline, nb).memory_proposal == ""
    pipeline._llm.complete_chat.assert_not_called()  # no trigger word, no model call

    pipeline._llm.complete_chat.return_value = "NONE"
    result = ask(pipeline, nb, query="What should I remember about heaps?")
    assert result.memory_proposal == "" and result.agent_status == "completed"


def test_memory_page_api(nb):
    client = TestClient(app)
    entry = client.post("/api/memory/entries", json={"text": "The user is a beginner."}).json()
    client.put(f"/api/memory/entries/{entry['id']}", json={"text": "The user studies music."})
    ask(make_pipeline(), nb)

    page = client.get("/api/memory", params={"notebook_id": nb["id"]}).json()
    assert [e["text"] for e in page["entries"]] == ["The user studies music."]
    assert page["sections"][0]["section_path"] == SECTION and page["sections"][0]["ask_count"] == 1

    client.delete("/api/memory/sections", params={"notebook_id": nb["id"]})
    client.delete(f"/api/memory/entries/{entry['id']}")
    page = client.get("/api/memory", params={"notebook_id": nb["id"]}).json()
    assert page == {"entries": [], "sections": []}
