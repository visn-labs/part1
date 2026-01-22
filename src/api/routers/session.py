"""
Session-aware analysis router for Insights V2.

Provides stateful, agentic endpoints for:
1. Session management
2. Intelligent video analysis with orchestration
3. Object tracking across cameras
4. Cluster overview and pulse
"""
from __future__ import annotations

import time
from datetime import datetime
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException, Header, Depends
from pydantic import BaseModel, Field

from ...config import get_settings
from ...state.session import SessionManager, SessionState
from ...state.global_state import get_global_state
from ...agents.orchestrator import OrchestratorAgent, AnalysisIntent, GridStrategy
from ...agents.context_scout import ContextScoutAgent, SpatiotemporalQuery
from ...agents.summarizer import SummarizerAgent, SummaryType
from ...agents.cluster_analyst import ClusterAnalystAgent
from ...rag import GridAwareRagPipeline
from .video import get_video_data


router = APIRouter()

# Shared instances
_session_manager: Optional[SessionManager] = None
_orchestrator: Optional[OrchestratorAgent] = None
_context_scout: Optional[ContextScoutAgent] = None
_summarizer: Optional[SummarizerAgent] = None
_cluster_analyst: Optional[ClusterAnalystAgent] = None
_rag_pipeline: Optional[GridAwareRagPipeline] = None


def get_session_manager() -> SessionManager:
    """Get or create the session manager."""
    global _session_manager
    if _session_manager is None:
        _session_manager = SessionManager()
    return _session_manager


def get_orchestrator() -> OrchestratorAgent:
    """Get or create the orchestrator agent."""
    global _orchestrator
    if _orchestrator is None:
        _orchestrator = OrchestratorAgent()
    return _orchestrator


def get_context_scout() -> ContextScoutAgent:
    """Get or create the context scout agent."""
    global _context_scout
    if _context_scout is None:
        _context_scout = ContextScoutAgent()
    return _context_scout


def get_summarizer() -> SummarizerAgent:
    """Get or create the summarizer agent."""
    global _summarizer
    if _summarizer is None:
        _summarizer = SummarizerAgent()
    return _summarizer


def get_cluster_analyst() -> ClusterAnalystAgent:
    """Get or create the cluster analyst agent."""
    global _cluster_analyst
    if _cluster_analyst is None:
        _cluster_analyst = ClusterAnalystAgent()
    return _cluster_analyst


def get_rag_pipeline() -> GridAwareRagPipeline:
    """Get or create the RAG pipeline."""
    global _rag_pipeline
    if _rag_pipeline is None:
        settings = get_settings()
        _rag_pipeline = GridAwareRagPipeline(
            default_grid_size=settings.default_grid_size,
        )
    return _rag_pipeline


async def get_session(
    x_session_id: Optional[str] = Header(None),
) -> SessionState:
    """
    Get or create a session from header.
    
    If X-Session-ID header is provided, retrieves existing session.
    Otherwise creates a new session.
    """
    sm = get_session_manager()
    
    if x_session_id:
        session = sm.get_session(x_session_id)
        if session:
            return session
        # Session expired or invalid - create new
    
    # Create new session
    return sm.create_session()


# =============================================================================
# REQUEST/RESPONSE MODELS
# =============================================================================

class SessionCreateResponse(BaseModel):
    """Response for session creation."""
    session_id: str
    created_at: str
    expires_in_seconds: int


class SessionStatusResponse(BaseModel):
    """Response for session status."""
    session_id: str
    active_cluster: Optional[str]
    active_camera: Optional[str]
    conversation_length: int
    tracked_entities: int
    created_at: str


class AnalyzeRequest(BaseModel):
    """Request for intelligent video analysis."""
    
    prompt: Optional[str] = Field(
        default=None,
        description="Natural language prompt for analysis. If not provided, defaults to scene description.",
        examples=[
            "Summarize what happened in this video",
            "How many people walked through the entrance?",
            "Track the red car that appeared at 00:01:30",
        ],
    )
    video_id: Optional[str] = Field(
        default=None,
        description="Optional: Specific video ID to analyze. If not provided, system will use global scope to find available videos.",
    )
    cluster_id: Optional[str] = Field(
        default=None,
        description="Optional: Cluster context for analysis. If not provided, searches across all clusters.",
    )
    camera_id: Optional[str] = Field(
        default=None,
        description="Optional: Camera context for analysis. If provided with cluster_id, narrows retrieval to specific camera.",
    )
    time_start: Optional[str] = Field(
        default=None,
        description="Optional: Start of time range for analysis (ISO format). If not provided, uses first available frame.",
    )
    time_end: Optional[str] = Field(
        default=None,
        description="Optional: End of time range for analysis (ISO format). If not provided, uses last available frame.",
    )


class AnalyzeResponse(BaseModel):
    """Response from intelligent analysis."""
    
    session_id: str
    video_id: str
    intent: Dict[str, Any]
    strategy: Dict[str, Any]
    result: str
    evidence: List[Dict[str, Any]]
    agents_used: List[str]
    processing_time_ms: int


class TrackRequest(BaseModel):
    """Request for object tracking."""
    
    entity_description: str = Field(
        ...,
        description="Description of entity to track",
        examples=["red sedan", "person in blue jacket"],
    )
    origin_camera: Optional[str] = Field(
        default=None,
        description="Camera where entity was last seen. If not provided, uses session context or searches globally.",
    )
    origin_time: Optional[str] = Field(
        default=None,
        description="ISO timestamp when entity was last seen. If not provided, uses current time.",
    )
    cluster_id: Optional[str] = Field(
        default=None,
        description="Cluster to search within. If not provided, uses session context or searches globally.",
    )
    direction: str = Field(
        default="forward",
        description="Search direction: 'forward', 'backward', or 'both'",
    )
    max_travel_time: float = Field(
        default=300.0,
        description="Maximum travel time to consider (seconds)",
    )


class TrackResponse(BaseModel):
    """Response from tracking query."""
    
    session_id: str
    entity_description: str
    search_windows: List[Dict[str, Any]]
    estimated_cost: Dict[str, Any]
    origin: Dict[str, Any]


class ClusterPulseResponse(BaseModel):
    """Response for cluster pulse."""
    
    cluster_id: str
    summary: str
    activity_level: str
    camera_activity: Dict[str, Dict[str, Any]]
    peak_times: List[str]
    quiet_times: List[str]
    patterns: List[str]
    anomalies: List[str]
    generated_at: str


class SetLocationRequest(BaseModel):
    """Request to set user location with multi-source detection support."""
    # Video context (existing fields)
    cluster_id: Optional[str] = Field(None, description="Target cluster ID")
    camera_id: Optional[str] = Field(None, description="Target camera ID within cluster")
    
    # Location detection inputs (new fields)
    location_text: Optional[str] = Field(
        None,
        description="User-provided location text (e.g., 'Downtown Seattle office', '123 Main St'). Will be parsed by PHI-4.",
        example="Downtown Seattle, near Pike Place Market"
    )
    use_device_location: bool = Field(
        False,
        description="Attempt to get location from Windows Geolocation API"
    )
    use_ip_location: bool = Field(
        False,
        description="Use IP-based geocoding as fallback"
    )
    coordinates: Optional[Dict[str, float]] = Field(
        None,
        description="Direct coordinates input: {'latitude': 47.6, 'longitude': -122.3}",
        example={"latitude": 47.6062, "longitude": -122.3321}
    )


class SetLocationResponse(BaseModel):
    """Response from location setting endpoint."""
    session_id: str
    active_cluster: Optional[str]
    active_camera: Optional[str]
    
    # Standardized location data
    location: Optional[Dict[str, Any]] = Field(
        None,
        description="Standardized location information"
    )
    location_source: Optional[str] = Field(
        None,
        description="Source of location data: user_text, device_gps, ip_geocode, manual"
    )
    location_display: Optional[str] = Field(
        None,
        description="Human-readable location string"
    )


# =============================================================================
# SESSION ENDPOINTS
# =============================================================================

@router.post(
    "/session",
    response_model=SessionCreateResponse,
    summary="Create a new session",
    description="Creates a new user session for stateful interactions.",
)
async def create_session() -> SessionCreateResponse:
    """Create a new user session."""
    sm = get_session_manager()
    session = sm.create_session()
    
    return SessionCreateResponse(
        session_id=session.session_id,
        created_at=datetime.fromtimestamp(session.created_at).isoformat(),
        expires_in_seconds=sm.session_timeout,  # Already an int (seconds)
    )


@router.get(
    "/session/status",
    response_model=SessionStatusResponse,
    summary="Get session status",
    description="Get the current status of the session.",
)
async def get_session_status(
    session: SessionState = Depends(get_session),
) -> SessionStatusResponse:
    """Get session status."""
    return SessionStatusResponse(
        session_id=session.session_id,
        active_cluster=session.current_cluster_id,
        active_camera=session.current_camera_id,
        conversation_length=len(session.conversation_history),
        tracked_entities=len(session.tracked_entities),
        created_at=datetime.fromtimestamp(session.created_at).isoformat(),
    )


@router.post(
    "/session/location",
    response_model=SetLocationResponse,
    summary="Set user location",
    description="""
Set the user's current location context with multi-source detection.

**Location Detection Priority:**
1. **User Text** (if provided): Parsed by PHI-4 to extract structured location
2. **Device GPS** (if use_device_location=true): Windows Geolocation API
3. **IP Geocoding** (if use_ip_location=true): Approximate location from IP
4. **Direct Coordinates** (if provided): Used as-is with optional reverse geocoding

All location data is standardized to a common schema including:
- Address fields (address_line, city, state_province, country, postal_code)
- Coordinates (latitude, longitude, altitude)
- Accuracy and confidence metrics
- Source tracking for audit purposes
""",
)
async def set_location(
    request: SetLocationRequest,
    session: SessionState = Depends(get_session),
) -> SetLocationResponse:
    """Set user location context with multi-source detection."""
    from ...utils.location import get_location_detector, StandardLocation, LocationSource
    
    # Set video context if provided
    if request.cluster_id:
        session.set_location(request.cluster_id, request.camera_id)
    
    # Detect location using 3-tier system
    location_data: Optional[StandardLocation] = None
    detector = get_location_detector()
    
    # Priority 1: Direct coordinates (manual input)
    if request.coordinates and "latitude" in request.coordinates and "longitude" in request.coordinates:
        location_data = StandardLocation.from_coordinates(
            latitude=request.coordinates["latitude"],
            longitude=request.coordinates["longitude"],
            source=LocationSource.MANUAL,
        )
        # Optionally reverse geocode to get address
        enriched = await detector.reverse_geocode(
            location_data.latitude,
            location_data.longitude,
        )
        if enriched:
            enriched.source = LocationSource.MANUAL
            location_data = enriched
    
    # Priority 2: User text parsing via PHI-4
    elif request.location_text and request.location_text.strip():
        location_data = await detector.detect_location(
            user_text=request.location_text,
            try_device_location=False,
            try_ip_geocode=False,
        )
    
    # Priority 3: Device location (Windows Geolocation)
    elif request.use_device_location:
        location_data = await detector.detect_location(
            user_text=None,
            try_device_location=True,
            try_ip_geocode=request.use_ip_location,
        )
    
    # Priority 4: IP geocoding only
    elif request.use_ip_location:
        location_data = await detector.detect_location(
            user_text=None,
            try_device_location=False,
            try_ip_geocode=True,
        )
    
    # Store location in session if detected
    if location_data:
        # Store as session metadata
        if not hasattr(session, 'location_data'):
            session.location_data = {}
        session.location_data = location_data.to_dict()
    
    # Build response
    return SetLocationResponse(
        session_id=session.session_id,
        active_cluster=session.current_cluster_id,
        active_camera=session.current_camera_id,
        location=location_data.to_dict() if location_data else None,
        location_source=location_data.source.value if location_data else None,
        location_display=location_data.get_display_string() if location_data else None,
    )


# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def _sanitize_param(value: Optional[str]) -> Optional[str]:
    """Sanitize request parameters - treat placeholder/default values as None."""
    if value is None:
        return None
    # Treat common placeholder values as empty/None
    placeholder_values = {"string", "", "null", "none", "undefined"}
    if value.lower().strip() in placeholder_values:
        return None
    return value


def _get_default_prompt() -> str:
    """Get default analysis prompt when none provided."""
    return """Provide a comprehensive GLOBAL summary of this video.

Describe:
1. The overall scene/setting and what is happening
2. Key events or activities that occur from beginning to end
3. Any notable changes or patterns throughout the video
4. The general narrative or story the video tells

Treat all frames as moments from one continuous video, not separate images. Focus on the video as a whole."""


# =============================================================================
# INTELLIGENT ANALYSIS ENDPOINTS
# =============================================================================

@router.post(
    "/analyze",
    response_model=AnalyzeResponse,
    summary="Intelligent video analysis",
    description="""
Analyze video content using the intelligent orchestration system.

**Smart Keyframe Retrieval:**
The system automatically determines which keyframes to use:
1. If video_id provided: Uses that specific video's keyframes
2. If cluster_id + camera_id provided: Retrieves keyframes from that camera
3. If only cluster_id provided: Samples keyframes across all cameras in cluster
4. No parameters: Uses global scope to search all available videos

**How it works:**
1. Orchestrator parses your prompt to determine intent and intricacy level
2. Smart retrieval selects relevant keyframes based on context
3. Calculates optimal grid strategy (size, count, sampling)
4. Routes to appropriate agent(s) for processing
5. Returns results with evidence chain

**Supported intents:**
- Summary: "Summarize what happened"
- Reasoning: "How many people...", "Is there any..."
- Tracking: "Track the...", "Where did... go"
- Search: "Find all instances of..."

**Session state:**
- Sessions are created automatically (no explicit creation needed)
- Conversation history is maintained
- Previous observations inform current analysis
- Visual memory tracks entities across queries
    """,
)
async def analyze_video(
    request: AnalyzeRequest,
    session: SessionState = Depends(get_session),
) -> AnalyzeResponse:
    """Perform intelligent video analysis."""
    from ...storage.retrieval import get_retrieval_service
    from datetime import datetime
    
    start_time = time.time()
    
    # Use default prompt if none provided or if placeholder
    prompt = _sanitize_param(request.prompt) or _get_default_prompt()
    
    # Sanitize input parameters - treat 'string' and other placeholders as None
    req_cluster_id = _sanitize_param(request.cluster_id)
    req_camera_id = _sanitize_param(request.camera_id)
    req_video_id = _sanitize_param(request.video_id)
    req_time_start = _sanitize_param(request.time_start)
    req_time_end = _sanitize_param(request.time_end)
    
    # Resolve cluster/camera context
    # Priority: request params > session state > None (global scope for keyframe discovery)
    cluster_id = req_cluster_id or session.current_cluster_id
    camera_id = req_camera_id or session.current_camera_id
    video_id = req_video_id
    
    # Update session location if provided (only if valid)
    if req_cluster_id:
        session.set_location(req_cluster_id, req_camera_id)
    
    # Parse time range if provided
    time_range = None
    if req_time_start or req_time_end:
        try:
            ts = datetime.fromisoformat(req_time_start) if req_time_start else None
            te = datetime.fromisoformat(req_time_end) if req_time_end else None
            time_range = (ts, te)
        except ValueError:
            pass  # Ignore invalid time formats
    
    # Smart keyframe retrieval with agent-based discovery (global scope if no context)
    retrieval_service = get_retrieval_service()
    keyframes, retrieval_context = await retrieval_service.get_relevant_keyframes(
        query=prompt,
        cluster_id=cluster_id,
        camera_id=camera_id,
        video_id=video_id,
        time_range=time_range,
        max_keyframes=200,  # Reasonable default
        session=session,  # Pass session for context-aware discovery
    )
    
    if not keyframes:
        # Try to get from video store as fallback
        if video_id:
            try:
                video_data = await get_video_data(video_id)
                keyframes = video_data.get("keyframes", [])
            except HTTPException:
                pass
    
    if not keyframes:
        discovery_info = retrieval_context.get("discovery_reasoning", "No discovery reasoning available")
        scope_info = retrieval_context.get("search_scope", "unknown")
        raise HTTPException(
            status_code=400,
            detail=(
                f"No keyframes found. Discovery scope: {scope_info}. "
                f"Reasoning: {discovery_info}. "
                f"Please upload videos first using POST /video/upload, or check that "
                f"the specified cluster/camera has processed videos."
            ),
        )
    
    # Determine effective video_id for logging
    effective_video_id = video_id or (retrieval_context.get("video_ids_used", [None])[0] if retrieval_context.get("video_ids_used") else "multi_source")
    
    # Get agents
    orchestrator = get_orchestrator()
    pipeline = get_rag_pipeline()
    summarizer = get_summarizer()
    
    # Create analysis plan
    plan = orchestrator.create_analysis_plan(
        prompt=prompt,
        video_id=effective_video_id,
        cluster_id=cluster_id,
        camera_id=camera_id,
        total_keyframes=len(keyframes),
        video_duration=0.0,  # Not always available in multi-source mode
        session=session,
    )
    
    # Add to conversation history
    session.add_conversation_turn(
        role="user",
        content=prompt,
        metadata={
            "video_id": effective_video_id,
            "retrieval_source": retrieval_context.get("source"),
            "keyframe_count": len(keyframes),
        },
    )
    
    # Execute based on intent
    agents_used = []
    result_text = ""
    evidence = []
    
    intent = plan["intent"]
    strategy = plan["strategy"]
    
    # CRITICAL: Limit keyframes to strategy target before grid creation
    # The strategy specifies total_frames_target (e.g., 18 frames for 2 3x3 grids)
    # We must limit the input keyframes to this count, otherwise grid stacker
    # will create more grids than intended
    total_frames_target = strategy.get("total_frames_target", 18)
    if len(keyframes) > total_frames_target:
        print(f"Limiting keyframes: {len(keyframes)} -> {total_frames_target} (strategy target)")
        keyframes = keyframes[:total_frames_target]
    
    try:
        if intent["mode"] == "summary":
            agents_used.append("summarizer")
            
            # Build context
            time_context = summarizer.get_temporal_context()
            cluster_pulse = summarizer.get_cluster_context(cluster_id) if cluster_id else None
            
            summary_result = await pipeline.summarize_video(
                keyframes=keyframes,
                video_id=effective_video_id,
                grid_size=strategy["grid_size"],
                video_metadata={
                    "cluster_id": cluster_id,
                    "camera_id": camera_id,
                    "cluster_pulse": cluster_pulse.summary if cluster_pulse else None,
                    "time_context": time_context,
                    "retrieval_context": retrieval_context,
                },
            )
            result_text = summary_result.get("summary", "")
            
        elif intent["mode"] == "reasoning":
            agents_used.append("visual_reasoning")
            
            reason_result = await pipeline.reason_video(
                keyframes=keyframes,
                video_id=effective_video_id,
                question=prompt,
                grid_size=strategy["grid_size"],
                video_metadata={
                    "cluster_id": cluster_id,
                    "camera_id": camera_id,
                    "retrieval_context": retrieval_context,
                },
            )
            result_text = reason_result.get("answer", "")
            
        elif intent["mode"] == "tracking":
            agents_used.extend(["context_scout", "visual_reasoning"])
            
            # Use context scout to plan search
            scout = get_context_scout()
            
            # Parse time from entities or use current
            origin_time = datetime.now()
            if intent.get("time_references"):
                # Use first time reference
                pass  # Would parse time reference
            
            # Get entity description from prompt if not extracted
            entity_desc = " ".join(intent.get("extracted_entities", []))
            if not entity_desc.strip():
                # Extract from prompt - use the prompt as the tracking target description
                entity_desc = prompt
            
            query = SpatiotemporalQuery(
                origin_cluster=cluster_id or "unknown",
                origin_camera=camera_id or "unknown",
                origin_time=origin_time,
                entity_description=entity_desc,
            )
            
            windows = scout.plan_tracking_search(query, session)
            evidence = [w.to_dict() for w in windows[:5]]
            
            # Actually execute visual reasoning on the keyframes for tracking
            # Build a tracking-specific query
            tracking_query = f"""TRACKING TASK: {prompt}

You are tracking an entity across camera feeds. Analyze the keyframes and:
1. Identify all appearances of the target entity
2. Note the timestamps and camera locations
3. Describe the movement pattern and timeline
4. Report any interactions or notable events

Provide a comprehensive tracking report with timeline."""
            
            track_result = await pipeline.reason_video(
                keyframes=keyframes,
                video_id=effective_video_id,
                question=tracking_query,
                grid_size=strategy["grid_size"],
                video_metadata={
                    "cluster_id": cluster_id,
                    "camera_id": camera_id,
                    "tracking_entity": entity_desc,
                    "search_windows": len(windows),
                    "retrieval_context": retrieval_context,
                },
            )
            
            result_text = track_result.get("answer", "")
            if not result_text or result_text.startswith("Error"):
                result_text = f"Tracking search planned across {len(windows)} camera windows. "
                result_text += f"Primary search: {windows[0].camera_id if windows else 'none'}. "
                result_text += "No visual analysis available - please ensure keyframes are loaded."
            
        else:
            # Default to reasoning
            agents_used.append("visual_reasoning")
            
            reason_result = await pipeline.reason_video(
                keyframes=keyframes,
                video_id=effective_video_id,
                question=prompt,
                grid_size=strategy["grid_size"],
            )
            result_text = reason_result.get("answer", "")
    
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Analysis failed: {str(e)}",
        )
    
    # Add assistant response to history
    session.add_conversation_turn(
        role="assistant",
        content=result_text,
        metadata={"agents_used": agents_used},
    )
    
    processing_time = int((time.time() - start_time) * 1000)
    
    return AnalyzeResponse(
        session_id=session.session_id,
        video_id=effective_video_id,
        intent=intent,
        strategy=strategy,
        result=result_text,
        evidence=evidence,
        agents_used=agents_used,
        processing_time_ms=processing_time,
    )


# =============================================================================
# TRACKING ENDPOINTS
# =============================================================================

@router.post(
    "/track",
    response_model=TrackResponse,
    summary="Plan object tracking search",
    description="""
Plan a spatiotemporal search for tracking an entity across cameras.

**How it works:**
1. Context Scout consults the Living Map topology
2. Calculates reachable cameras within travel time
3. Generates (CameraID, StartTime, EndTime) search windows
4. Estimates search cost (keyframes, grids needed)

**The result includes:**
- Prioritized list of search windows
- Estimated travel times between cameras
- Confidence scores based on map knowledge
- Cost estimate for full search
    """,
)
async def plan_tracking(
    request: TrackRequest,
    session: SessionState = Depends(get_session),
) -> TrackResponse:
    """Plan tracking search across cameras."""
    scout = get_context_scout()
    
    # Sanitize inputs
    cluster_id = _sanitize_param(request.cluster_id) or session.current_cluster_id or "default_cluster"
    origin_camera = _sanitize_param(request.origin_camera) or session.current_camera_id or "default_camera"
    origin_time_str = _sanitize_param(request.origin_time)
    
    # Parse origin time - default to now if not provided or invalid
    origin_time = datetime.now()
    if origin_time_str:
        try:
            origin_time = datetime.fromisoformat(origin_time_str)
        except ValueError:
            # Invalid format - use current time instead of failing
            pass
    
    # Create query with sanitized values
    query = SpatiotemporalQuery(
        origin_cluster=cluster_id,
        origin_camera=origin_camera,
        origin_time=origin_time,
        entity_description=request.entity_description,
        direction=request.direction,
        max_travel_time=request.max_travel_time,
    )
    
    # Plan search
    windows = scout.plan_tracking_search(query, session)
    
    # Estimate cost
    cost = scout.estimate_search_cost(windows)
    
    # Track entity in session
    entity_id = f"entity_{int(time.time())}"
    session.track_entity(
        entity_id=entity_id,
        entity_type="unknown",
        description=request.entity_description,
        first_seen={
            "cluster_id": cluster_id,
            "camera_id": origin_camera,
            "time": origin_time.isoformat(),
        },
    )
    
    return TrackResponse(
        session_id=session.session_id,
        entity_description=request.entity_description,
        search_windows=[w.to_dict() for w in windows],
        estimated_cost=cost,
        origin={
            "cluster_id": cluster_id,
            "camera_id": origin_camera,
            "time": origin_time.isoformat(),
        },
    )


# =============================================================================
# CLUSTER ENDPOINTS
# =============================================================================

@router.get(
    "/cluster/{cluster_id}/pulse",
    response_model=ClusterPulseResponse,
    summary="Get cluster activity pulse",
    description="""
Get the current activity pulse for a cluster.

**Cluster Pulse includes:**
- Activity level (very_low, low, normal, high, very_high)
- Per-camera activity breakdown
- Peak and quiet times
- Identified patterns
- Detected anomalies vs baseline

**The pulse is updated periodically** by the Cluster Analyst agent.
    """,
)
async def get_cluster_pulse(
    cluster_id: str,
    period_hours: float = 1.0,
) -> ClusterPulseResponse:
    """Get cluster activity pulse."""
    from ...storage.video_registry import list_videos_by_cluster, get_all_videos
    
    # Sanitize cluster_id
    clean_cluster_id = _sanitize_param(cluster_id)
    if not clean_cluster_id:
        raise HTTPException(
            status_code=400,
            detail="Valid cluster_id is required. Placeholder values like 'string' are not accepted.",
        )
    
    analyst = get_cluster_analyst()
    
    try:
        # Generate fresh report
        report = analyst.analyze_cluster(clean_cluster_id, period_hours)
        
        return ClusterPulseResponse(
            cluster_id=clean_cluster_id,
            summary=report.summary,
            activity_level=report.activity_level,
            camera_activity=report.camera_activity,
            peak_times=report.peak_times,
            quiet_times=report.quiet_times,
            patterns=report.patterns,
            anomalies=report.anomalies,
            generated_at=report.generated_at.isoformat(),
        )
    except Exception as e:
        # Check if cluster exists in registry (has videos)
        video_ids = list_videos_by_cluster(clean_cluster_id)
        
        if video_ids:
            # Cluster has videos but no analysis yet - provide helpful message
            return ClusterPulseResponse(
                cluster_id=clean_cluster_id,
                summary=f"Cluster '{clean_cluster_id}' has {len(video_ids)} video(s) registered. Run analysis queries (POST /analyze) to generate activity pulse from actual content.",
                activity_level="unknown",
                camera_activity={},
                peak_times=[],
                quiet_times=[],
                patterns=[f"Found {len(video_ids)} registered video(s)"],
                anomalies=[],
                generated_at=datetime.now().isoformat(),
            )
        else:
            # No videos at all - need to upload
            all_videos = get_all_videos()
            if all_videos:
                available_clusters = sorted(set(v.get("cluster_id", "unknown") for v in all_videos if v.get("cluster_id")))
                return ClusterPulseResponse(
                    cluster_id=clean_cluster_id,
                    summary=f"Cluster '{clean_cluster_id}' not found. Available clusters: {', '.join(available_clusters)}. Upload videos to this cluster or use an existing one.",
                    activity_level="unknown",
                    camera_activity={},
                    peak_times=[],
                    quiet_times=[],
                    patterns=[f"System has {len(all_videos)} total video(s) in {len(available_clusters)} cluster(s)"],
                    anomalies=[],
                    generated_at=datetime.now().isoformat(),
                )
            else:
                # No videos in entire system
                return ClusterPulseResponse(
                    cluster_id=clean_cluster_id,
                    summary="No videos uploaded to the system yet. Use POST /video/upload to add video data, or check Azure blob storage connection.",
                    activity_level="unknown",
                    camera_activity={},
                    peak_times=[],
                    quiet_times=[],
                    patterns=[],
                    anomalies=[],
                    generated_at=datetime.now().isoformat(),
                )


@router.get(
    "/cluster/{cluster_id}/overview",
    summary="Get cluster overview",
    description="Get a spatial overview of the cluster including camera topology.",
)
async def get_cluster_overview(
    cluster_id: str,
) -> Dict[str, Any]:
    """Get cluster spatial overview."""
    from ...living_map.topology import LivingMap, CameraNode, CameraStatus
    from ...living_map.traversal import SpatialQuery
    from ...storage.video_registry import list_videos_by_cluster, get_video_entry
    
    # Sanitize cluster_id
    clean_cluster_id = _sanitize_param(cluster_id)
    if not clean_cluster_id:
        raise HTTPException(
            status_code=400,
            detail="Valid cluster_id is required. Placeholder values like 'string' are not accepted.",
        )
    
    living_map = LivingMap()
    spatial = SpatialQuery(living_map)
    
    # Try to get topology-based overview first
    overview = spatial.get_cluster_overview(clean_cluster_id)
    
    # If cluster not found in topology, try to build from video registry
    if "error" in overview:
        # Get videos for this cluster from registry
        video_ids = list_videos_by_cluster(clean_cluster_id)
        
        if not video_ids:
            return {
                "cluster_id": clean_cluster_id,
                "status": "no_data",
                "message": f"No videos or topology found for cluster '{clean_cluster_id}'. Upload videos to populate the cluster.",
                "camera_count": 0,
                "video_count": 0,
            }
        
        # Build topology from video registry and try again
        cameras = set()
        cluster_topology = living_map.ensure_cluster(clean_cluster_id, name=clean_cluster_id)
        
        for vid in video_ids:
            entry = get_video_entry(vid)
            if entry and entry.get("camera_id"):
                camera_id = entry["camera_id"]
                cameras.add(camera_id)
                
                # Add camera to topology if not present
                if not cluster_topology.get_camera(camera_id):
                    camera_node = CameraNode(
                        camera_id=camera_id,
                        cluster_id=clean_cluster_id,
                        name=camera_id,
                        status=CameraStatus.ACTIVE,
                    )
                    cluster_topology.add_camera(camera_node)
        
        # Now try to get the topology-based overview again
        overview = spatial.get_cluster_overview(clean_cluster_id)
        
        # If still has error (shouldn't happen), return registry fallback
        if "error" in overview:
            return {
                "cluster_id": clean_cluster_id,
                "status": "from_registry",
                "message": "Overview built from video registry",
                "camera_count": len(cameras),
                "video_count": len(video_ids),
                "cameras": list(cameras),
                "video_ids": video_ids[:10],
            }
        
        # Add video count to topology overview
        overview["video_count"] = len(video_ids)
        overview["status"] = "synced_from_registry"
    
    return overview
