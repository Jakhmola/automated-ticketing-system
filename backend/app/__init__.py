"""FastAPI application setup for Automated Ticketing System"""
import os
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse


def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""
    app = FastAPI(title="Automated Ticketing System", version="0.1.0")

    # CORS
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],  # tighten later
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Static frontend (mounted from ../frontend/static)
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '../..'))
    static_dir = os.path.join(base_dir, 'frontend', 'static')
    templates_dir = os.path.join(base_dir, 'frontend', 'templates')
    index_path = os.path.join(templates_dir, 'index.html')

    if os.path.isdir(static_dir):
        app.mount("/static", StaticFiles(directory=static_dir), name="static")

        @app.get("/", include_in_schema=False)
        async def serve_index():
            return FileResponse(index_path)

    # Mount routers
    from app.routes.chat import router as chat_router
    from app.routes.tickets import router as tickets_router
    app.include_router(chat_router, prefix="/api")
    app.include_router(tickets_router, prefix="/api")

    @app.get("/health")
    async def health_root():
        return {"status": "ok", "service": "automated-ticketing"}

    return app

app = create_app()
