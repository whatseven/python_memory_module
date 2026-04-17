from __future__ import annotations

from fastapi import Request

from domain.memory.services.memory_service import MemoryService


def get_memory_service(request: Request) -> MemoryService:
    return request.app.state.memory_service

