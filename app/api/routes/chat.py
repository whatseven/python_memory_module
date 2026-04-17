from __future__ import annotations

import asyncio

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.concurrency import run_in_threadpool

from app.api.schemas.chat import ChatCompleteRequest, ChatCompleteResponse, MemoryStatusResponse
from domain.chat.services.chat_service import ChatService

router = APIRouter(prefix="/chat", tags=["chat"])


def _get_chat_service(request: Request) -> ChatService:
    return request.app.state.chat_service


def _get_semaphore(request: Request) -> asyncio.Semaphore:
    return request.app.state.chat_semaphore


@router.post("/complete", response_model=ChatCompleteResponse)
async def chat_complete(payload: ChatCompleteRequest, request: Request) -> ChatCompleteResponse:
    service = _get_chat_service(request)
    semaphore = _get_semaphore(request)

    async with semaphore:
        try:
            result = await run_in_threadpool(
                service.complete,
                session_key=payload.session_key,
                message=payload.message,
                diary_name=payload.diary_name,
                core_tags=payload.core_tags,
                top_k=payload.top_k,
                persona=payload.persona,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(status_code=500, detail=f"chat failed: {exc}") from exc

    return ChatCompleteResponse(**result)


@router.get("/memory-status", response_model=MemoryStatusResponse)
async def memory_status(
    request: Request,
    session_key: str = Query(..., min_length=1),
) -> MemoryStatusResponse:
    service = _get_chat_service(request)
    try:
        result = await run_in_threadpool(service.memory_status, session_key)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"memory-status failed: {exc}") from exc
    return MemoryStatusResponse(**result)
