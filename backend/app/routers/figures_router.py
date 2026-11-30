"""Serve a textbook figure's image."""

from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse

from ..services.figures.service import get_figure

router = APIRouter(prefix="/api/figures", tags=["figures"])


@router.get("/{figure_id}")
async def figure_info(figure_id: str) -> dict:
    fig = get_figure(figure_id)
    if fig is None:
        raise HTTPException(status_code=404, detail="Figure not found.")
    return {k: fig[k] for k in ("id", "document_id", "page", "caption", "description", "width", "height", "status")}


@router.get("/{figure_id}/image")
async def figure_image(figure_id: str) -> FileResponse:
    fig = get_figure(figure_id)
    # The path comes from our own table, never from the request.
    if fig is None or not Path(fig["file_path"]).is_file():
        raise HTTPException(status_code=404, detail="Figure not found.")
    return FileResponse(fig["file_path"], media_type="image/jpeg")
