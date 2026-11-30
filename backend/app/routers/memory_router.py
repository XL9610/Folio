"""FastAPI router — the memory page: view, edit and clear long-term memory."""

from __future__ import annotations

from fastapi import APIRouter
from pydantic import BaseModel, Field

from ..repositories.document_repository import list_documents
from ..services import memory
from ._common import resolve_notebook_id

router = APIRouter(prefix="/api/memory", tags=["memory"])


class EntryRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=500)


@router.get("")
async def get_memory(notebook_id: str = "default") -> dict:
    notebook_id = resolve_notebook_id(notebook_id)
    names = {d["id"]: d.get("display_title") or d.get("filename") or "" for d in list_documents(notebook_id)}
    sections = [{**row, "document": names.get(row["document_id"], "")} for row in memory.study_record(notebook_id)]
    return {"entries": memory.list_entries(), "sections": sections}


@router.post("/entries")
async def add_entry(request: EntryRequest) -> dict:
    return memory.save_entry(request.text)


@router.put("/entries/{entry_id}")
async def edit_entry(entry_id: str, request: EntryRequest) -> dict:
    return memory.save_entry(request.text, entry_id)


@router.delete("/entries/{entry_id}")
async def delete_entry(entry_id: str) -> dict:
    memory.delete_entry(entry_id)
    return {"status": "deleted"}


@router.delete("/entries")
async def clear_entries() -> dict:
    memory.clear_entries()
    return {"status": "cleared"}


@router.delete("/sections")
async def clear_sections(notebook_id: str = "default", document_id: str = "", section_path: str = "") -> dict:
    """Forget one section's question count, or the whole notebook's when no section is named."""
    notebook_id = resolve_notebook_id(notebook_id)
    if section_path:
        memory.forget_section(notebook_id, document_id, section_path)
    else:
        memory.clear_study_record(notebook_id)
    return {"status": "cleared"}
