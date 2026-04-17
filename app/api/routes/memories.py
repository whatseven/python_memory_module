from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException

from app.api.schemas.memory import (
    DeleteFileRequest,
    IndexDirRequest,
    IndexFileRequest,
    SearchRequest,
    SyncDirRequest,
)
from app.core.deps import get_memory_service
from domain.memory.services.memory_service import MemoryService

router = APIRouter(prefix="/memories", tags=["memories"])


@router.post("/index")
async def index_file(
    payload: IndexFileRequest,
    service: MemoryService = Depends(get_memory_service),
) -> dict[str, Any]:
    try:
        return service.ingest_file(
            diary_name=payload.diary_name,
            file_path=payload.file_path,
            content=payload.content,
            agent_id=payload.agent_id,
            diary_path=payload.diary_path,
        )
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"index failed: {exc}") from exc


@router.post("/search")
async def search(
    payload: SearchRequest,
    service: MemoryService = Depends(get_memory_service),
) -> dict[str, Any]:
    try:
        return service.search(
            query=payload.query,
            top_k=payload.top_k,
            tag_top_k=payload.tag_top_k,
            diary_name=payload.diary_name,
            core_tags=payload.core_tags,
            tag_boost=payload.tag_boost,
            core_boost=payload.core_boost,
        )
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"search failed: {exc}") from exc


@router.post("/index-dir")
async def index_dir(
    payload: IndexDirRequest,
    service: MemoryService = Depends(get_memory_service),
) -> dict[str, Any]:
    try:
        return service.index_directory(
            diary_name=payload.diary_name,
            dir_path=payload.dir_path,
            agent_id=payload.agent_id,
            recursive=payload.recursive,
        )
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"index-dir failed: {exc}") from exc


@router.post("/sync-dir")
async def sync_dir(
    payload: SyncDirRequest,
    service: MemoryService = Depends(get_memory_service),
) -> dict[str, Any]:
    try:
        return service.sync_directory(
            diary_name=payload.diary_name,
            dir_path=payload.dir_path,
            agent_id=payload.agent_id,
            recursive=payload.recursive,
        )
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"sync-dir failed: {exc}") from exc


@router.post("/delete-file")
async def delete_file(
    payload: DeleteFileRequest,
    service: MemoryService = Depends(get_memory_service),
) -> dict[str, Any]:
    try:
        return service.delete_by_file_path(payload.file_path)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"delete failed: {exc}") from exc

