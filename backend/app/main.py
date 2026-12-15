from contextlib import asynccontextmanager
from typing import AsyncGenerator

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.app.api.events import router as events_router
from backend.app.api.hls import router as hls_router
from backend.app.api.library import router as library_router
from backend.app.api.pipeline import router as pipeline_router
from backend.app.api.settings import router as settings_router
from backend.app.api.sync import router as sync_router
from backend.app.api.uploads import router as uploads_router
from backend.app.config import settings
from backend.app.services.events import reconcile_orphaned_active_jobs
from backend.app.services.inventory import scan_all_uploaded_videos


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    # Ensure storage directories exist
    settings.upload_dir.mkdir(parents=True, exist_ok=True)
    settings.processing_dir.mkdir(parents=True, exist_ok=True)
    settings.hls_dir.mkdir(parents=True, exist_ok=True)
    settings.thumbnails_dir.mkdir(parents=True, exist_ok=True)
    reconcile_orphaned_active_jobs()
    app.state.startup_scan = scan_all_uploaded_videos()
    yield


app = FastAPI(
    title=settings.app_name,
    version="0.1.0",
    lifespan=lifespan,
)

# CORS configuration for frontend development
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(uploads_router)
app.include_router(events_router)
app.include_router(pipeline_router)
app.include_router(hls_router)
app.include_router(sync_router)
app.include_router(library_router)
app.include_router(settings_router)


@app.get("/healthz", tags=["health"])
async def health_check() -> dict[str, str]:
    return {"status": "ok", "service": settings.app_name}


# Mount production frontend static files if dist directory is present
if settings.frontend_dist_dir.is_dir():
    from fastapi.staticfiles import StaticFiles
    app.mount("/", StaticFiles(directory=settings.frontend_dist_dir, html=True), name="frontend")

