"""
Video processing router for Insights V2.

Handles video upload, keyframe extraction, and Azure storage upload.
"""
from __future__ import annotations

import os
import pathlib
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException, BackgroundTasks
from pydantic import BaseModel, Field

from ...keyframes import extract_keyframes, extract_keyframes_with_metrics, get_pipeline_context
from ...storage import upload_keyframe_bundle, generate_video_id, register_video, video_exists, get_video_entry
from ...grid_stacker import KeyframeGridStacker, create_grid_stacks
from ...config import get_settings

router = APIRouter()

# In-memory storage for processed videos (also persisted to registry)
_VIDEO_STORE: Dict[str, Dict[str, Any]] = {}


class VideoProcessRequest(BaseModel):
    """Request model for video processing."""
    
    video_path: str = Field(
        ...,
        description="Local path to the video file to process",
        examples=["/path/to/video.mp4", "C:\\Videos\\sample.mp4"],
    )
    cluster_id: str = Field(
        ...,
        description="Cluster identifier for organization (e.g., building_a, campus_north)",
    )
    camera_id: str = Field(
        ...,
        description="Camera identifier within the cluster (e.g., entrance_cam, parking_cam_01)",
    )
    upload_to_azure: bool = Field(
        default=True,
        description="Whether to upload keyframes to Azure Blob Storage",
    )
    
    # Keyframe Extraction Parameters (optional)
    max_keyframes: int = Field(
        default=1000,
        ge=1,
        le=5000,
        description="Maximum number of keyframes to extract (default: 1000)",
    )
    motion_threshold: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Motion detection threshold (0.0-1.0). Lower = more sensitive. Auto-calibrated if not set.",
    )
    texture_threshold: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Texture change threshold (0.0-1.0). Lower = more sensitive. Auto-calibrated if not set.",
    )
    min_frame_gap: int = Field(
        default=5,
        ge=1,
        le=100,
        description="Minimum frames between keyframes to avoid duplicates",
    )
    
    # Video Metadata (optional)
    comments: Optional[str] = Field(
        default=None,
        description="Optional comments or notes about this video",
    )
    location_description: Optional[str] = Field(
        default=None,
        description="Human-readable description of camera location",
    )
    recording_date: Optional[str] = Field(
        default=None,
        description="Recording date in ISO format (YYYY-MM-DD)",
    )


class VideoProcessResponse(BaseModel):
    """Response model for video processing."""
    
    video_id: str = Field(description="Unique video identifier (use this for subsequent analysis calls)")
    video_path: str = Field(description="Original video file path")
    cluster_id: str = Field(description="Cluster identifier")
    camera_id: str = Field(description="Camera identifier")
    keyframe_count: int = Field(description="Number of keyframes extracted")
    duration_seconds: float = Field(description="Video duration in seconds")
    azure_uploaded: bool = Field(description="Whether keyframes were uploaded to Azure")
    azure_blob_prefix: Optional[str] = Field(default=None, description="Azure blob path prefix for uploaded keyframes")
    processing_time_seconds: float = Field(description="Time taken to process video")
    keyframes: List[Dict[str, Any]] = Field(description="List of extracted keyframe metadata")
    metadata: Optional[Dict[str, Any]] = Field(default=None, description="Video metadata including comments, location, etc.")


class VideoStatusResponse(BaseModel):
    """Response model for video status."""
    
    video_id: str
    exists: bool
    cluster_id: Optional[str] = None
    camera_id: Optional[str] = None
    keyframe_count: int = 0
    has_azure_data: bool = False


@router.post(
    "/process",
    response_model=VideoProcessResponse,
    summary="Process a video file",
    description="""
Process a local video file to extract keyframes and optionally upload to Azure.

**Workflow:**
1. Extract keyframes using hybrid motion/texture detection
2. Optionally upload keyframes to Azure Blob Storage
3. Store in memory for subsequent analysis calls

**Note:** Grid stacking is handled dynamically by the agents during analysis, not during video processing.

**Returns:** Video ID and processing results for use with analysis endpoints.
    """,
)
async def process_video(request: VideoProcessRequest) -> VideoProcessResponse:
    """
    Process a video file: extract keyframes, upload to Azure.
    
    This is the main entry point for video processing. After successful processing,
    use the returned video_id with the analysis endpoints.
    
    Grid creation is handled dynamically by the agentic system during analysis.
    """
    import time
    start_time = time.time()
    
    # Validate video path
    if not os.path.isfile(request.video_path):
        raise HTTPException(
            status_code=400,
            detail=f"Video file not found: {request.video_path}",
        )
    
    # Generate consistent, deterministic video_id from content hash
    # This ensures same video always maps to same Azure storage location
    video_id = generate_video_id(
        video_path=request.video_path,
        cluster_id=request.cluster_id,
        camera_id=request.camera_id,
    )
    
    # Check if video already processed
    if video_exists(video_id):
        # Check both in-memory store and registry
        existing = _VIDEO_STORE.get(video_id)
        if existing:
            # Return existing video data with a clear message
            from ...storage.video_registry import get_video_entry
            registry_entry = get_video_entry(video_id)
            
            return VideoProcessResponse(
                video_id=video_id,
                video_path=request.video_path,
                cluster_id=request.cluster_id,
                camera_id=request.camera_id,
                keyframe_count=len(existing.get("keyframes", [])),
                duration_seconds=existing.get("duration", 0.0),
                azure_uploaded=existing.get("azure_result") is not None,
                azure_blob_prefix=existing.get("azure_result", {}).get("blob_prefix"),
                processing_time_seconds=0.0,
                keyframes=[
                    {
                        "id": kf.get("id"),
                        "timestamp": kf.get("timestamp"),
                        "frame_index": kf.get("frame_index"),
                        "stage": kf.get("stage"),
                    }
                    for kf in existing.get("keyframes", [])
                ],
                metadata={
                    **(existing.get("metadata") or {}),
                    "_notice": "This video has already been processed. Returning existing data.",
                    "_already_exists": True,
                },
            )
        else:
            # Video exists in registry but not in memory - return info about it
            from ...storage.video_registry import get_video_entry
            registry_entry = get_video_entry(video_id)
            if registry_entry:
                return VideoProcessResponse(
                    video_id=video_id,
                    video_path=request.video_path,
                    cluster_id=request.cluster_id,
                    camera_id=request.camera_id,
                    keyframe_count=registry_entry.get("keyframe_count", 0),
                    duration_seconds=0.0,
                    azure_uploaded=True,  # It's in the registry, so it was uploaded
                    azure_blob_prefix=registry_entry.get("blob_prefix"),
                    processing_time_seconds=0.0,
                    keyframes=[],
                    metadata={
                        "_notice": "This video was previously processed and exists in Azure storage. Keyframes can be retrieved from blob storage.",
                        "_already_exists": True,
                        "_registered_at": registry_entry.get("registered_at"),
                    },
                )
    
    settings = get_settings()
    
    # Build extraction config with request parameters
    config = {
        "output_dir": settings.output_dir,
        "jpeg_quality": settings.jpeg_quality,
        "progress_bar": settings.enable_progress_bar,
        "verbose": settings.verbose,
        "max_keyframes": request.max_keyframes,
        "min_frame_gap": request.min_frame_gap,
    }
    
    # Add optional threshold overrides if provided
    if request.motion_threshold is not None:
        config["motion_threshold"] = request.motion_threshold
    if request.texture_threshold is not None:
        config["texture_threshold"] = request.texture_threshold
    
    try:
        # Extract keyframes with metrics
        keyframes, frame_metrics, score_summary = extract_keyframes_with_metrics(
            request.video_path,
            config=config,
        )
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to extract keyframes: {str(e)}",
        )
    
    if not keyframes:
        raise HTTPException(
            status_code=400,
            detail="No keyframes extracted from video. Video may be too short or static.",
        )
    
    # Assign consistent IDs to keyframes including cluster/camera context
    for idx, kf in enumerate(keyframes):
        kf["id"] = f"{request.cluster_id}_{request.camera_id}_kf_{idx:04d}"
        kf["video_id"] = video_id
        kf["cluster_id"] = request.cluster_id
        kf["camera_id"] = request.camera_id
    
    # Upload to Azure if requested
    azure_uploaded = False
    azure_result = None
    azure_blob_prefix = None
    
    if request.upload_to_azure:
        try:
            azure_result = upload_keyframe_bundle(
                keyframes,
                video_id=video_id,
                cluster_id=request.cluster_id,
                camera_id=request.camera_id,
                include_metadata=True,
            )
            azure_uploaded = azure_result.get("uploaded", False)
            azure_blob_prefix = azure_result.get("blob_prefix")
        except Exception as e:
            # Log but don't fail - Azure upload is optional
            print(f"Warning: Azure upload failed: {e}")
    
    # Calculate duration
    timestamps = [kf.get("timestamp", 0) for kf in keyframes]
    duration = max(timestamps) - min(timestamps) if timestamps else 0
    
    # Build video metadata
    video_metadata = {
        "comments": request.comments,
        "location_description": request.location_description,
        "recording_date": request.recording_date,
        "extraction_config": {
            "max_keyframes": request.max_keyframes,
            "motion_threshold": request.motion_threshold,
            "texture_threshold": request.texture_threshold,
            "min_frame_gap": request.min_frame_gap,
        },
    }
    
    # Store in memory with consistent IDs
    _VIDEO_STORE[video_id] = {
        "video_id": video_id,
        "video_path": request.video_path,
        "cluster_id": request.cluster_id,
        "camera_id": request.camera_id,
        "keyframes": keyframes,
        "frame_metrics": frame_metrics,
        "score_summary": score_summary,
        "azure_result": azure_result,
        "metadata": video_metadata,
        "duration": duration,
    }
    
    # Register in persistent registry for cross-session access
    register_video(
        video_id=video_id,
        video_path=request.video_path,
        cluster_id=request.cluster_id,
        camera_id=request.camera_id,
        keyframe_count=len(keyframes),
        metadata=video_metadata,
    )
    
    processing_time = time.time() - start_time
    
    # Build response
    return VideoProcessResponse(
        video_id=video_id,
        video_path=request.video_path,
        cluster_id=request.cluster_id,
        camera_id=request.camera_id,
        keyframe_count=len(keyframes),
        duration_seconds=duration,
        azure_uploaded=azure_uploaded,
        azure_blob_prefix=azure_blob_prefix,
        processing_time_seconds=processing_time,
        keyframes=[
            {
                "id": kf.get("id"),
                "timestamp": kf.get("timestamp"),
                "frame_index": kf.get("frame_index"),
                "stage": kf.get("stage"),
            }
            for kf in keyframes
        ],
        metadata=video_metadata,
    )


@router.get(
    "/{video_id}/status",
    response_model=VideoStatusResponse,
    summary="Get video processing status",
)
async def get_video_status(video_id: str) -> VideoStatusResponse:
    """Check if a video has been processed and is available for analysis."""
    # Check in-memory store first
    if video_id in _VIDEO_STORE:
        data = _VIDEO_STORE[video_id]
        return VideoStatusResponse(
            video_id=video_id,
            exists=True,
            cluster_id=data.get("cluster_id"),
            camera_id=data.get("camera_id"),
            keyframe_count=len(data.get("keyframes", [])),
            has_azure_data=data.get("azure_result") is not None,
        )
    
    # Check video registry (Azure-backed videos)
    from ...storage.video_registry import get_video_entry
    entry = get_video_entry(video_id)
    
    if not entry:
        return VideoStatusResponse(
            video_id=video_id,
            exists=False,
        )
    
    return VideoStatusResponse(
        video_id=video_id,
        exists=True,
        cluster_id=entry.get("cluster_id"),
        camera_id=entry.get("camera_id"),
        keyframe_count=entry.get("keyframe_count", 0),
        has_azure_data=True,  # If in registry, it's in Azure
    )


@router.get(
    "/{video_id}/keyframes",
    summary="Get keyframe list for a video",
)
async def get_keyframes(video_id: str) -> Dict[str, Any]:
    """Get the list of keyframes for a processed video."""
    # Try in-memory store first
    if video_id in _VIDEO_STORE:
        data = _VIDEO_STORE[video_id]
        keyframes = data.get("keyframes", [])
        
        return {
            "video_id": video_id,
            "count": len(keyframes),
            "keyframes": [
                {
                    "id": kf.get("id"),
                    "timestamp": kf.get("timestamp"),
                    "frame_index": kf.get("frame_index"),
                    "stage": kf.get("stage"),
                }
                for kf in keyframes
            ],
        }
    
    # Fetch from Azure via retrieval service
    from ...storage.retrieval import get_retrieval_service
    from ...storage.video_registry import get_video_entry
    
    entry = get_video_entry(video_id)
    if not entry:
        raise HTTPException(
            status_code=404,
            detail=f"Video not found: {video_id}. Video may not be processed or uploaded to Azure.",
        )
    
    retrieval_service = get_retrieval_service()
    keyframes = await retrieval_service.get_keyframes_for_video(
        video_id,
        cluster_id=entry.get("cluster_id"),
        camera_id=entry.get("camera_id"),
    )
    
    return {
        "video_id": video_id,
        "count": len(keyframes),
        "keyframes": [
            {
                "id": kf.get("id"),
                "timestamp": kf.get("timestamp"),
                "frame_index": kf.get("frame_index"),
                "stage": kf.get("stage", "unknown"),
            }
            for kf in keyframes
        ],
    }


@router.get(
    "/{video_id}/grids",
    summary="Get grid stacks for a video",
)
async def get_grids(video_id: str) -> Dict[str, Any]:
    """Get the grid stack information for a processed video."""
    # Try in-memory store first
    if video_id in _VIDEO_STORE:
        data = _VIDEO_STORE[video_id]
        grids = data.get("grids", [])
        
        return {
            "video_id": video_id,
            "grid_size": data.get("grid_size", 2),
            "count": len(grids),
            "grids": [g.to_dict() for g in grids],
        }
    
    # For Azure-backed videos, we need to generate grids on-demand
    from ...storage.retrieval import get_retrieval_service
    from ...storage.video_registry import get_video_entry
    
    entry = get_video_entry(video_id)
    if not entry:
        raise HTTPException(
            status_code=404,
            detail=f"Video not found: {video_id}. Video may not be processed or uploaded to Azure.",
        )
    
    # Fetch keyframes and create grids
    retrieval_service = get_retrieval_service()
    keyframes = await retrieval_service.get_keyframes_for_video(
        video_id,
        cluster_id=entry.get("cluster_id"),
        camera_id=entry.get("camera_id"),
    )
    
    if not keyframes:
        return {
            "video_id": video_id,
            "grid_size": 2,
            "count": 0,
            "grids": [],
        }
    
    # Create grids using the grid stacker
    grids = create_grid_stacks(keyframes, n=2)
    
    return {
        "video_id": video_id,
        "grid_size": 2,
        "count": len(grids),
        "grids": [g.to_dict() for g in grids],
    }


@router.delete(
    "/{video_id}",
    summary="Delete a processed video",
)
async def delete_video(video_id: str) -> Dict[str, Any]:
    """Remove a video from the in-memory store."""
    if video_id not in _VIDEO_STORE:
        raise HTTPException(
            status_code=404,
            detail=f"Video not found: {video_id}",
        )
    
    del _VIDEO_STORE[video_id]
    return {"deleted": True, "video_id": video_id}


# Internal function to get video data
async def get_video_data(video_id: str) -> Dict[str, Any]:
    """Get stored video data (for internal use by analysis endpoints)."""
    # Check in-memory store first
    if video_id in _VIDEO_STORE:
        return _VIDEO_STORE[video_id]
    
    # Fetch from Azure via retrieval service
    from ...storage.retrieval import get_retrieval_service
    from ...storage.video_registry import get_video_entry
    
    entry = get_video_entry(video_id)
    if not entry:
        raise HTTPException(
            status_code=404,
            detail=f"Video not found: {video_id}. Video may not be processed or uploaded to Azure.",
        )
    
    retrieval_service = get_retrieval_service()
    keyframes = await retrieval_service.get_keyframes_for_video(
        video_id,
        cluster_id=entry.get("cluster_id"),
        camera_id=entry.get("camera_id"),
    )
    
    # Build video data structure compatible with analysis endpoints
    video_data = {
        "video_id": video_id,
        "cluster_id": entry.get("cluster_id"),
        "camera_id": entry.get("camera_id"),
        "keyframes": keyframes,
        "metadata": entry.get("metadata", {}),
    }
    
    return video_data
