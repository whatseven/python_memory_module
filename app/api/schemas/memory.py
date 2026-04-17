from __future__ import annotations

from pydantic import BaseModel, Field


class IndexFileRequest(BaseModel):
    diary_name: str
    file_path: str
    content: str
    agent_id: str | None = None
    diary_path: str | None = None


class SearchRequest(BaseModel):
    query: str
    top_k: int = Field(default=10, ge=1, le=200)
    tag_top_k: int = Field(default=20, ge=1, le=200)
    diary_name: str | None = None
    core_tags: list[str] = Field(default_factory=list)
    tag_boost: float = 0.35
    core_boost: float = 1.33


class IndexDirRequest(BaseModel):
    diary_name: str
    dir_path: str
    agent_id: str | None = None
    recursive: bool = True


class SyncDirRequest(BaseModel):
    diary_name: str
    dir_path: str
    agent_id: str | None = None
    recursive: bool = True


class DeleteFileRequest(BaseModel):
    file_path: str

