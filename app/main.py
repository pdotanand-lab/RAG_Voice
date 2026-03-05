"""
FastAPI main application entry point.
RAG Calling Agent - AI-powered voice assistant with retrieval augmented generation.
"""
import logging
import os
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from app.api import rag_routes, voice_routes, admin_routes
from app.config import settings

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler('rag_agent.log')
    ]
)

logger = logging.getLogger(__name__)

# Create FastAPI application
app = FastAPI(
    title="RAG Calling Agent",
    description="AI-powered calling agent with Retrieval Augmented Generation",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

# Configure CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allow all origins
    allow_credentials=True,
    allow_methods=["*"],  # Allow all methods
    allow_headers=["*"],  # Allow all headers
)

# Mount static files directory
static_dir = os.path.join(os.path.dirname(__file__), "static")
if os.path.exists(static_dir):
    app.mount("/static", StaticFiles(directory=static_dir), name="static")

# Include routers
app.include_router(rag_routes.router, prefix="/api/v1", tags=["RAG"])
app.include_router(voice_routes.router, prefix="/api/v1/voice", tags=["Voice"])
app.include_router(admin_routes.router, prefix="/api/v1", tags=["Admin"])


@app.get("/")
async def root():
    """Root endpoint - health check."""
    return {"status": "running"}


@app.get("/favicon.ico")
async def favicon():
    """Serve favicon."""
    favicon_path = os.path.join(os.path.dirname(__file__), "static", "favicon.ico")
    if os.path.exists(favicon_path):
        return FileResponse(favicon_path)
    return {"error": "Favicon not found"}


@app.get("/voice-test")
async def voice_test():
    """Serve the browser-based voice agent test console."""
    page_path = os.path.join(os.path.dirname(__file__), "static", "test_voice.html")
    return FileResponse(page_path, media_type="text/html")


@app.on_event("startup")
async def startup_event():
    """Run on application startup."""
    logger.info("RAG Calling Agent starting up...")
    logger.info(f"LLM Model: {settings.llm_model}")
    logger.info(f"Vector Store: {settings.vector_store_type}")
    logger.info(f"Chunk Size: {settings.chunk_size}")
    logger.info(f"Retrieval Top-K: {settings.retrieval_top_k}")


@app.on_event("shutdown")
async def shutdown_event():
    """Run on application shutdown."""
    logger.info("RAG Calling Agent shutting down...")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "app.main:app",
        host=settings.server_host,
        port=settings.server_port,
        reload=True
    )
