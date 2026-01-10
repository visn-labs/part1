"""
Diagnostic router for Azure Blob Storage inspection.

Provides endpoints to diagnose Azure connectivity and data detection issues.
"""
from __future__ import annotations

from typing import Any, Dict, List

from fastapi import APIRouter, HTTPException, Query

from ...utils.azure_inspector import get_inspector

router = APIRouter()


@router.get(
    "/test-connection",
    summary="Test Azure Blob Storage connection",
    description="Test if the application can connect to Azure Blob Storage.",
)
async def test_azure_connection() -> Dict[str, Any]:
    """Test Azure connection."""
    try:
        inspector = get_inspector()
        result = inspector.test_connection()
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get(
    "/containers",
    summary="List all storage containers",
    description="List all containers in the Azure storage account.",
)
async def list_containers() -> Dict[str, Any]:
    """List all containers."""
    try:
        inspector = get_inspector()
        containers = inspector.list_containers()
        return {
            "count": len(containers),
            "containers": containers,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get(
    "/container-info",
    summary="Get target container information",
    description="Get information about the configured container.",
)
async def get_container_info() -> Dict[str, Any]:
    """Get container info."""
    try:
        inspector = get_inspector()
        return inspector.get_container_info()
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get(
    "/scan-structure",
    summary="Scan blob storage structure",
    description="""
Scan and analyze the complete blob storage structure.

Returns:
- All clusters found
- Cameras per cluster
- Videos per camera
- Sample blob paths for inspection

Use this to diagnose why existing data isn't being detected.
    """,
)
async def scan_blob_structure(
    max_blobs: int = Query(default=1000, ge=10, le=10000, description="Maximum blobs to scan"),
) -> Dict[str, Any]:
    """Scan blob structure."""
    try:
        inspector = get_inspector()
        return inspector.scan_blob_structure(max_blobs=max_blobs)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get(
    "/list-by-prefix",
    summary="List blobs by prefix",
    description="List all blobs matching a specific prefix.",
)
async def list_blobs_by_prefix(
    prefix: str = Query(..., description="Blob name prefix to search"),
    max_results: int = Query(default=100, ge=1, le=1000, description="Maximum results"),
) -> Dict[str, Any]:
    """List blobs by prefix."""
    try:
        inspector = get_inspector()
        blobs = inspector.list_blobs_by_prefix(prefix, max_results)
        return {
            "prefix": prefix,
            "count": len(blobs),
            "blobs": blobs,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get(
    "/cluster/{cluster_id}/videos",
    summary="Get cluster videos",
    description="Get all videos for a specific cluster from Azure.",
)
async def get_cluster_videos(cluster_id: str) -> Dict[str, Any]:
    """Get cluster videos."""
    try:
        inspector = get_inspector()
        return inspector.get_cluster_videos(cluster_id)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get(
    "/full-diagnostic",
    summary="Full diagnostic report",
    description="""
Get a comprehensive diagnostic report including:
- Connection test
- Container list
- Target container info
- Complete blob structure scan
- Configuration details

Use this as the primary diagnostic endpoint.
    """,
)
async def get_full_diagnostic() -> Dict[str, Any]:
    """Get full diagnostic report."""
    try:
        inspector = get_inspector()
        return inspector.get_full_diagnostic()
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post(
    "/bootstrap-from-azure",
    summary="Bootstrap video registry from Azure",
    description="""
Scan Azure Blob Storage and populate the video registry with all existing videos.

This is automatically called on startup, but can be manually triggered to:
- Refresh the registry after external uploads
- Recover from registry corruption
- Force re-sync with Azure

Returns statistics about videos discovered and registered.
    """,
)
async def bootstrap_from_azure() -> Dict[str, Any]:
    """Bootstrap video registry from Azure."""
    try:
        from ...storage.azure_bootstrap import bootstrap_from_azure as do_bootstrap
        result = do_bootstrap()
        
        # Also sync to LivingMap if successful
        if result.get("status") == "success":
            try:
                from ...storage.video_registry import sync_registry_to_living_map
                map_result = sync_registry_to_living_map()
                result["living_map_sync"] = map_result
            except Exception as e:
                result["living_map_sync"] = {"error": str(e)}
        
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
