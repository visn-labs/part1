"""
FastAPI application for Insights V2.

Main application setup and router registration.
"""
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from .routers import video, analysis, system, session, diagnostic
from ..state.global_state import get_global_state


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Application lifespan context manager.
    
    Handles startup and shutdown tasks.
    """
    # Startup
    global_state = get_global_state()
    print("Insights V2 starting up...")
    print(f"Global state initialized: {global_state}")
    
    # Bootstrap video registry from Azure
    print("Bootstrapping video registry from Azure Blob Storage...")
    try:
        from ..storage.azure_bootstrap import bootstrap_from_azure
        result = bootstrap_from_azure()
        
        if result.get("status") == "success":
            print(f"✓ Azure bootstrap complete:")
            print(f"  - Videos found: {result.get('videos_found', 0)}")
            print(f"  - Videos registered: {result.get('videos_registered', 0)}")
            print(f"  - Clusters: {', '.join(result.get('clusters', []))}")
            
            # Also sync to LivingMap
            try:
                from ..storage.video_registry import sync_registry_to_living_map
                map_result = sync_registry_to_living_map()
                print(f"  - LivingMap synced: {map_result.get('clusters', 0)} clusters, {map_result.get('cameras', 0)} cameras")
            except Exception as e:
                print(f"  - Warning: LivingMap sync failed: {e}")
        else:
            print(f"⚠ Azure bootstrap failed: {result.get('message', 'Unknown error')}")
    except Exception as e:
        print(f"⚠ Azure bootstrap error: {e}")
    
    yield
    
    # Shutdown
    print("Insights V2 shutting down...")


def create_app() -> FastAPI:
    """
    Create and configure the FastAPI application.
    
    Returns:
        Configured FastAPI app instance.
    """
    app = FastAPI(
        title="Insights V2 API",
        version="2.0.0",
        description="""
# Insights V2 - Agentic Video Analysis Pipeline

A comprehensive, state-aware video analysis system featuring:
- Intelligent orchestration with intricacy evaluation
- Spatiotemporal object tracking across cameras
- Living Map camera topology with learned travel times
- Cluster pulse activity summaries

## Session Management
- `POST /session` - Create a new session
- `GET /session/status` - Get session status
- `POST /session/location` - Set user location context

## Intelligent Analysis
- `POST /analyze` - AI-orchestrated video analysis
- `POST /track` - Plan object tracking across cameras

## Cluster Operations
- `GET /cluster/{id}/pulse` - Get cluster activity pulse
- `GET /cluster/{id}/overview` - Get spatial topology overview

## Video Processing
- `POST /video/process` - Upload and process a video file

## Video Analysis (legacy)
- `POST /video/{video_id}/summarize` - Generate video summary
- `POST /video/{video_id}/reason` - Answer questions about video
- `POST /video/{video_id}/metadata` - Generate cluster metadata

## Key Features
- **Agentic Architecture**: Orchestrator, Context Scout, Visual Reasoning, Summarizer
- **State Management**: Session tracking, visual memory, conversation history
- **Living Map**: Camera topology with travel times learned from observations
- **Burned-in Metadata**: Frame IDs and timestamps visible in grid cells
- **Cluster Pulse**: Periodic activity summaries with anomaly detection
        """,
        docs_url="/docs",
        redoc_url="/redoc",
        lifespan=lifespan,
    )
    
    # CORS middleware
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    
    # Register routers
    app.include_router(session.router, tags=["Session & Intelligent Analysis"])
    app.include_router(video.router, prefix="/video", tags=["Video Processing"])
    app.include_router(analysis.router, prefix="/video", tags=["Video Analysis (Legacy)"])
    app.include_router(diagnostic.router, prefix="/diagnostic", tags=["Azure Diagnostics"])
    app.include_router(system.router, tags=["System"])
    
    return app


# Default app instance
app = create_app()
