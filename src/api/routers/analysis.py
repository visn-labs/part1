"""
Video analysis router for Insights V2.

Provides the three main analysis endpoints:
1. Summarize - Generate video summary
2. Reason - Answer questions about video
3. Metadata - Generate cluster metadata
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from ...rag import GridAwareRagPipeline
from ...config import get_settings
from .video import get_video_data

router = APIRouter()

# Shared pipeline instance
_rag_pipeline: Optional[GridAwareRagPipeline] = None


def _sanitize_param(value: Optional[str]) -> Optional[str]:
    """Sanitize request parameters - treat placeholder/default values as None."""
    if value is None:
        return None
    placeholder_values = {"string", "", "null", "none", "undefined"}
    if value.lower().strip() in placeholder_values:
        return None
    return value


def get_rag_pipeline() -> GridAwareRagPipeline:
    """Get or create the RAG pipeline instance."""
    global _rag_pipeline
    if _rag_pipeline is None:
        settings = get_settings()
        _rag_pipeline = GridAwareRagPipeline(
            default_grid_size=settings.default_grid_size,
        )
    return _rag_pipeline


# =============================================================================
# REQUEST/RESPONSE MODELS
# =============================================================================

class SummarizeRequest(BaseModel):
    """Request model for video summarization."""
    
    query: Optional[str] = Field(
        default=None,
        description="Optional specific summarization query",
        examples=["Focus on people movements", "Summarize vehicle activity"],
    )
    grid_size: Optional[int] = Field(
        default=None,
        ge=1,
        le=4,
        description="Override grid size (NxN) for this request",
    )


class SummarizeResponse(BaseModel):
    """Response model for video summarization."""
    
    video_id: str
    mode: str = "summary"
    summary: str
    grid_count: int
    grid_size: int
    total_frames: int
    time_range: Dict[str, float]


class ReasonRequest(BaseModel):
    """Request model for video reasoning/Q&A."""
    
    question: str = Field(
        ...,
        description="Question to answer about the video content",
        examples=[
            "How many people are in the video?",
            "What activities are happening?",
            "Is there any unusual behavior?",
        ],
    )
    grid_size: Optional[int] = Field(
        default=None,
        ge=1,
        le=4,
        description="Override grid size (NxN) for this request",
    )


class ReasonResponse(BaseModel):
    """Response model for video reasoning."""
    
    video_id: str
    mode: str = "reasoning"
    question: str
    answer: str
    grid_count: int
    grid_size: int
    total_frames: int
    time_range: Dict[str, float]


class MetadataRequest(BaseModel):
    """Request model for cluster metadata generation."""
    
    cluster_id: Optional[str] = Field(
        default=None,
        description="Override cluster ID for metadata generation",
    )
    grid_size: Optional[int] = Field(
        default=None,
        ge=1,
        le=4,
        description="Override grid size (NxN) for this request",
    )
    include_detailed_positions: bool = Field(
        default=False,
        description="Include detailed frame position information",
    )


class MetadataResponse(BaseModel):
    """Response model for metadata generation."""
    
    video_id: str
    cluster_id: str
    mode: str = "metadata"
    metadata: str
    grid_count: int
    grid_size: int
    total_frames: int
    time_range: Dict[str, float]


# =============================================================================
# MAIN ANALYSIS ENDPOINTS
# =============================================================================

@router.post(
    "/{video_id}/summarize",
    response_model=SummarizeResponse,
    summary="Summarize video content",
    description="""
Generate a concise summary of the video content using keyframe grid analysis.

**How it works:**
1. Retrieves the pre-extracted keyframes and grid stacks for the video
2. Passes grid images to PHI-4 multimodal model with temporal context
3. PHI-4 analyzes the temporal sequence and generates a summary

**Grid Analysis:**
The keyframes are arranged in NxN grids (default 2x2) preserving temporal order:
- Top-left = earliest frame, Bottom-right = latest frame
- Each grid represents a segment of the video timeline
- Multiple grids cover the full video duration

**Best Practices:**
- Use specific queries for focused summaries (e.g., "Focus on vehicle movements")
- Adjust grid_size based on video complexity (larger grids = more context per request)
    """,
)
async def summarize_video(
    video_id: str,
    request: SummarizeRequest,
) -> SummarizeResponse:
    """Generate a summary of video content."""
    # Get video data
    video_data = await get_video_data(video_id)
    keyframes = video_data.get("keyframes", [])
    
    if not keyframes:
        raise HTTPException(
            status_code=400,
            detail="No keyframes available for this video",
        )
    
    # Get pipeline and process
    pipeline = get_rag_pipeline()
    
    try:
        result = await pipeline.summarize_video(
            keyframes=keyframes,
            video_id=video_id,
            query=request.query,
            grid_size=request.grid_size,
            video_metadata={
                "cluster_id": video_data.get("cluster_id"),
                "camera_id": video_data.get("camera_id"),
            },
        )
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Summary generation failed: {str(e)}",
        )
    
    return SummarizeResponse(
        video_id=video_id,
        mode="summary",
        summary=result.get("summary", ""),
        grid_count=result.get("grid_count", 0),
        grid_size=result.get("grid_size", 2),
        total_frames=result.get("total_frames", 0),
        time_range=result.get("time_range", {"start": 0, "end": 0}),
    )


@router.post(
    "/{video_id}/reason",
    response_model=ReasonResponse,
    summary="Answer questions about video",
    description="""
Answer questions about the video content using visual reasoning over keyframe grids.

**How it works:**
1. Retrieves the pre-extracted keyframes and grid stacks for the video
2. Passes grid images to PHI-4 multimodal model with the question
3. PHI-4 analyzes visual evidence across the temporal sequence to answer

**Reasoning Process:**
The model:
1. Identifies relevant visual evidence from each frame position
2. Considers temporal ordering (what happens first, what comes later)
3. Notes any ambiguities or missing information
4. Formulates an answer based ONLY on visual evidence

**Example Questions:**
- "How many people appear in the video?"
- "What activities are taking place?"
- "Are there any vehicles? What types?"
- "Is there any unusual or suspicious behavior?"
- "What is the weather/lighting condition?"
    """,
)
async def reason_video(
    video_id: str,
    request: ReasonRequest,
) -> ReasonResponse:
    """Answer a question about video content."""
    # Get video data
    video_data = await get_video_data(video_id)
    keyframes = video_data.get("keyframes", [])
    
    if not keyframes:
        raise HTTPException(
            status_code=400,
            detail="No keyframes available for this video",
        )
    
    if not request.question:
        raise HTTPException(
            status_code=400,
            detail="Question is required",
        )
    
    # Get pipeline and process
    pipeline = get_rag_pipeline()
    
    try:
        result = await pipeline.reason_video(
            keyframes=keyframes,
            video_id=video_id,
            question=request.question,
            grid_size=request.grid_size,
            video_metadata={
                "cluster_id": video_data.get("cluster_id"),
                "camera_id": video_data.get("camera_id"),
            },
        )
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Reasoning failed: {str(e)}",
        )
    
    return ReasonResponse(
        video_id=video_id,
        mode="reasoning",
        question=request.question,
        answer=result.get("answer", ""),
        grid_count=result.get("grid_count", 0),
        grid_size=result.get("grid_size", 2),
        total_frames=result.get("total_frames", 0),
        time_range=result.get("time_range", {"start": 0, "end": 0}),
    )


@router.post(
    "/{video_id}/metadata",
    response_model=MetadataResponse,
    summary="Generate cluster metadata",
    description="""
Generate structured metadata for a cluster of keyframes from the video.

**How it works:**
1. Retrieves the pre-extracted keyframes and grid stacks for the video
2. Passes grid images to PHI-4 with metadata extraction prompts
3. PHI-4 generates structured JSON metadata for the cluster

**Metadata Includes:**
- Scene description and temporal summary
- Detected objects (with persistence: constant/intermittent/brief)
- Detected activities (with confidence scores)
- People count and behaviors
- Environment details (indoor/outdoor, lighting, weather)
- Events detected (with temporal position)
- Anomalies (with severity levels)

**Use Cases:**
- Building searchable metadata indices
- Automated content tagging
- Event detection and logging
- Anomaly detection pipelines
    """,
)
async def generate_metadata(
    video_id: str,
    request: MetadataRequest,
) -> MetadataResponse:
    """Generate structured metadata for video content."""
    # Get video data
    video_data = await get_video_data(video_id)
    keyframes = video_data.get("keyframes", [])
    
    if not keyframes:
        raise HTTPException(
            status_code=400,
            detail="No keyframes available for this video",
        )
    
    # Sanitize and resolve cluster_id
    req_cluster_id = _sanitize_param(request.cluster_id)
    cluster_id = req_cluster_id or video_data.get("cluster_id", "default")
    
    # Get pipeline and process
    pipeline = get_rag_pipeline()
    
    try:
        result = await pipeline.generate_cluster_metadata(
            keyframes=keyframes,
            video_id=video_id,
            cluster_id=cluster_id,
            grid_size=request.grid_size,
            video_metadata={
                "camera_id": video_data.get("camera_id"),
                "video_path": video_data.get("video_path"),
            },
        )
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Metadata generation failed: {str(e)}",
        )
    
    return MetadataResponse(
        video_id=video_id,
        cluster_id=cluster_id,
        mode="metadata",
        metadata=result.get("metadata", ""),
        grid_count=result.get("grid_count", 0),
        grid_size=result.get("grid_size", 2),
        total_frames=result.get("total_frames", 0),
        time_range=result.get("time_range", {"start": 0, "end": 0}),
    )


# =============================================================================
# ADDITIONAL ANALYSIS ENDPOINTS
# =============================================================================

@router.get(
    "/{video_id}/metrics",
    summary="Get video metrics and scores",
)
async def get_video_metrics(video_id: str) -> Dict[str, Any]:
    """Get frame metrics and scoring information for a processed video."""
    video_data = await get_video_data(video_id)
    
    return {
        "video_id": video_id,
        "frame_metrics": video_data.get("frame_metrics", []),
        "score_summary": video_data.get("score_summary"),
    }


@router.post(
    "/{video_id}/custom-analysis",
    summary="Run custom analysis prompt",
)
async def custom_analysis(
    video_id: str,
    custom_prompt: str,
    grid_size: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Run a custom analysis prompt on the video keyframes.
    
    This endpoint allows arbitrary prompts for flexible analysis use cases.
    """
    video_data = await get_video_data(video_id)
    keyframes = video_data.get("keyframes", [])
    
    if not keyframes:
        raise HTTPException(
            status_code=400,
            detail="No keyframes available for this video",
        )
    
    pipeline = get_rag_pipeline()
    
    # Use summarize with custom query
    result = await pipeline.summarize_video(
        keyframes=keyframes,
        video_id=video_id,
        query=custom_prompt,
        grid_size=grid_size,
    )
    
    return {
        "video_id": video_id,
        "prompt": custom_prompt,
        "response": result.get("summary", ""),
        "grid_count": result.get("grid_count", 0),
    }
