"""
System router for Insights V2.

Health checks, configuration, and system status endpoints.
"""
from __future__ import annotations

from typing import Any, Dict, List

from fastapi import APIRouter

from ...config import get_settings

router = APIRouter()


@router.get(
    "/health",
    summary="Health check",
    description="Simple readiness probe for the API.",
)
async def health() -> Dict[str, str]:
    """Health check endpoint."""
    return {"status": "ok"}


@router.get(
    "/health/detailed",
    summary="Detailed health check",
    description="Comprehensive health check with connection status for all subsystems.",
)
async def detailed_health() -> Dict[str, Any]:
    """Detailed health check with connection diagnostics."""
    from ...storage.video_registry import get_all_videos
    from ...storage.azure_bootstrap import check_azure_connection
    from ...living_map.topology import LivingMap
    
    health_status = {
        "status": "healthy",
        "checks": {},
        "warnings": [],
        "errors": [],
    }
    
    # Check 1: Azure Blob Storage connection
    try:
        azure_result = check_azure_connection()
        if azure_result.get("connected"):
            health_status["checks"]["azure_storage"] = {
                "status": "ok",
                "container": azure_result.get("container"),
                "blob_count": azure_result.get("blob_count", 0),
            }
        else:
            health_status["checks"]["azure_storage"] = {
                "status": "error",
                "message": azure_result.get("message", "Connection failed"),
            }
            health_status["errors"].append("Azure Storage: " + azure_result.get("message", "Connection failed"))
            health_status["status"] = "degraded"
    except Exception as e:
        health_status["checks"]["azure_storage"] = {
            "status": "error",
            "message": str(e),
        }
        health_status["errors"].append(f"Azure Storage: {e}")
        health_status["status"] = "degraded"
    
    # Check 2: Video Registry
    try:
        all_videos = get_all_videos()
        video_count = len(all_videos)
        clusters = set(v.get("cluster_id") for v in all_videos.values() if v.get("cluster_id"))
        cameras = set(v.get("camera_id") for v in all_videos.values() if v.get("camera_id"))
        
        health_status["checks"]["video_registry"] = {
            "status": "ok",
            "video_count": video_count,
            "cluster_count": len(clusters),
            "camera_count": len(cameras),
            "clusters": sorted(list(clusters))[:10],
        }
        
        if video_count == 0:
            health_status["warnings"].append("No videos registered. Upload videos or run Azure bootstrap.")
    except Exception as e:
        health_status["checks"]["video_registry"] = {
            "status": "error",
            "message": str(e),
        }
        health_status["errors"].append(f"Video Registry: {e}")
    
    # Check 3: LivingMap Topology
    try:
        living_map = LivingMap()
        topology_clusters = living_map.get_all_clusters()
        
        camera_count = 0
        for cluster_id in topology_clusters:
            cluster = living_map.get_cluster_topology(cluster_id)
            if cluster:
                camera_count += len(cluster.cameras)
        
        health_status["checks"]["living_map"] = {
            "status": "ok",
            "cluster_count": len(topology_clusters),
            "camera_count": camera_count,
            "clusters": sorted(list(topology_clusters))[:10],
        }
        
        if len(topology_clusters) == 0:
            health_status["warnings"].append("LivingMap has no clusters. Upload videos to populate topology.")
    except Exception as e:
        health_status["checks"]["living_map"] = {
            "status": "error",
            "message": str(e),
        }
        health_status["errors"].append(f"LivingMap: {e}")
    
    # Check 4: PHI-4 Model endpoint
    settings = get_settings()
    if settings.phi4_endpoint:
        health_status["checks"]["phi4_model"] = {
            "status": "configured",
            "endpoint": settings.phi4_endpoint[:50] + "..." if len(settings.phi4_endpoint) > 50 else settings.phi4_endpoint,
            "model": settings.phi4_model_name,
        }
    else:
        health_status["checks"]["phi4_model"] = {
            "status": "warning",
            "message": "PHI-4 endpoint not configured",
        }
        health_status["warnings"].append("PHI-4 endpoint not configured. Set AZURE_PHI_ENDPOINT environment variable.")
        if health_status["status"] == "healthy":
            health_status["status"] = "degraded"
    
    # Overall status determination
    if health_status["errors"]:
        health_status["status"] = "unhealthy"
    elif health_status["warnings"]:
        health_status["status"] = "degraded"
    
    return health_status


@router.get(
    "/",
    summary="API Information",
    description="Get basic API information and available endpoints.",
)
async def root() -> Dict[str, Any]:
    """Root endpoint with API information."""
    return {
        "name": "Insights V2 API",
        "version": "2.0.0",
        "description": "Video analysis pipeline with grid-aware keyframe processing",
        "documentation": "/docs",
        "endpoints": {
            "video_processing": {
                "process": "POST /video/process",
                "status": "GET /video/{video_id}/status",
                "keyframes": "GET /video/{video_id}/keyframes",
                "grids": "GET /video/{video_id}/grids",
            },
            "analysis": {
                "summarize": "POST /video/{video_id}/summarize",
                "reason": "POST /video/{video_id}/reason",
                "metadata": "POST /video/{video_id}/metadata",
            },
            "system": {
                "health": "GET /health",
                "config": "GET /config",
            },
        },
    }


@router.get(
    "/config",
    summary="Get configuration",
    description="Get current configuration settings (non-sensitive).",
)
async def get_config() -> Dict[str, Any]:
    """Get current configuration (non-sensitive values only)."""
    settings = get_settings()
    
    return {
        "azure": {
            "container": settings.azure_blob_container,
            "folder_prefix": settings.azure_blob_folder_prefix,
            "connection_configured": bool(settings.azure_blob_connection_string),
        },
        "phi4": {
            "endpoint_configured": bool(settings.phi4_endpoint),
            "model_name": settings.phi4_model_name,
        },
        "grid": {
            "default_size": settings.default_grid_size,
            "max_size": settings.max_grid_size,
        },
        "keyframes": {
            "max_keyframes": settings.max_keyframes,
            "jpeg_quality": settings.jpeg_quality,
        },
        "processing": {
            "output_dir": settings.output_dir,
            "progress_bar": settings.enable_progress_bar,
            "verbose": settings.verbose,
        },
    }


@router.get(
    "/endpoints",
    summary="List all endpoints",
    description="Get a list of all available API endpoints with descriptions.",
)
async def list_endpoints() -> Dict[str, List[Dict[str, str]]]:
    """List all available endpoints."""
    return {
        "video_processing": [
            {
                "method": "POST",
                "path": "/video/process",
                "description": "Process a video file (extract keyframes, create grids, upload to Azure)",
            },
            {
                "method": "GET",
                "path": "/video/{video_id}/status",
                "description": "Check processing status of a video",
            },
            {
                "method": "GET",
                "path": "/video/{video_id}/keyframes",
                "description": "Get list of keyframes for a processed video",
            },
            {
                "method": "GET",
                "path": "/video/{video_id}/grids",
                "description": "Get grid stack information for a processed video",
            },
            {
                "method": "DELETE",
                "path": "/video/{video_id}",
                "description": "Delete a processed video from memory",
            },
        ],
        "analysis": [
            {
                "method": "POST",
                "path": "/video/{video_id}/summarize",
                "description": "Generate a summary of video content",
            },
            {
                "method": "POST",
                "path": "/video/{video_id}/reason",
                "description": "Answer questions about video content",
            },
            {
                "method": "POST",
                "path": "/video/{video_id}/metadata",
                "description": "Generate structured metadata for video cluster",
            },
            {
                "method": "GET",
                "path": "/video/{video_id}/metrics",
                "description": "Get frame metrics and scoring information",
            },
            {
                "method": "POST",
                "path": "/video/{video_id}/custom-analysis",
                "description": "Run a custom analysis prompt",
            },
        ],
        "system": [
            {
                "method": "GET",
                "path": "/health",
                "description": "Health check endpoint",
            },
            {
                "method": "GET",
                "path": "/",
                "description": "API information",
            },
            {
                "method": "GET",
                "path": "/config",
                "description": "Get current configuration",
            },
        ],
    }
