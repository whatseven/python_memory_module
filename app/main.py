from __future__ import annotations

import asyncio
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles

from app.api.routes.chat import router as chat_router
from app.api.routes.health import router as health_router
from app.api.routes.memories import router as memories_router
from app.core.config import Settings
from domain.chat.services.chat_service import ChatService
from domain.chat.services.context_builder import ContextBuilder
from domain.chat.services.diary_pipeline import DiaryPipeline
from domain.chat.services.folding_service import ConversationFoldingService
from domain.memory.services.memory_service import MemoryService
from infrastructure.llm.chat_client import ChatClient


WEB_DIR = Path(__file__).resolve().parent.parent / "web"


def create_app() -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        rag_params_path = os.getenv("RAG_PARAMS_PATH", "../rag_params.json")
        settings = Settings.from_env(rag_params_path=rag_params_path)

        memory_service = MemoryService(settings)

        chat_client = ChatClient(
            api_url=settings.chat_api_url,
            api_key=settings.chat_api_key,
            model=settings.chat_model,
            temperature=settings.chat_temperature,
            max_tokens=settings.chat_max_tokens,
            timeout_sec=settings.chat_timeout_sec,
        )
        summary_client = ChatClient(
            api_url=settings.summary_api_url,
            api_key=settings.summary_api_key,
            model=settings.summary_model,
            temperature=settings.summary_temperature,
            max_tokens=settings.summary_max_tokens,
            timeout_sec=settings.summary_timeout_sec,
        )
        diary_client = ChatClient(
            api_url=settings.diary_api_url,
            api_key=settings.diary_api_key,
            model=settings.diary_model,
            temperature=settings.diary_temperature,
            max_tokens=settings.diary_max_tokens,
            timeout_sec=settings.diary_timeout_sec,
        )

        folding_service = ConversationFoldingService(
            settings=settings,
            sql=memory_service.sql,
            embedder=memory_service.embedder,
            summary_client=summary_client,
        )
        context_builder = ContextBuilder(
            settings=settings,
            sql=memory_service.sql,
            folding_service=folding_service,
        )
        diary_pipeline = DiaryPipeline(
            settings=settings,
            sql=memory_service.sql,
            memory=memory_service,
            diary_client=diary_client,
        )
        chat_service = ChatService(
            settings=settings,
            memory_service=memory_service,
            sql_store=memory_service.sql,
            chat_client=chat_client,
            folding_service=folding_service,
            context_builder=context_builder,
            diary_pipeline=diary_pipeline,
        )

        app.state.settings = settings
        app.state.memory_service = memory_service
        app.state.chat_service = chat_service
        app.state.chat_semaphore = asyncio.Semaphore(settings.server_max_concurrency)
        try:
            yield
        finally:
            memory_service.close()

    app = FastAPI(title="Memory + Chat Backend", version="2.0.0", lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.include_router(health_router)
    app.include_router(memories_router)
    app.include_router(chat_router)

    if WEB_DIR.is_dir():
        app.mount("/ui", StaticFiles(directory=str(WEB_DIR), html=True), name="ui")

        @app.get("/", include_in_schema=False)
        async def _root_redirect() -> RedirectResponse:
            return RedirectResponse(url="/ui/")

    return app


app = create_app()
