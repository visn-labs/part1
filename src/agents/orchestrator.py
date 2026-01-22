"""
Orchestrator Agent - The central router for video analysis.

The Orchestrator:
1. Receives user prompts
2. Analyzes intent and determines strategy
3. Calculates optimal grid configuration
4. Routes to appropriate sub-agents
5. Enforces the "Max 5 Grids" rule
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

from ..config import get_settings
from ..state.session import SessionState
from ..state.global_state import get_global_state
from ..utils.scoring import CompositeScore, SignificanceTag


class IntricacyLevel(str, Enum):
    """
    Intricacy level determines analysis depth.
    
    LOW: General summary, broad overview
    MEDIUM: Balanced detail and efficiency
    HIGH: Fine-grained detail, specific object tracking
    """
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class AnalysisMode(str, Enum):
    """Analysis mode based on user intent."""
    SUMMARY = "summary"           # General video summary
    REASONING = "reasoning"       # Q&A about video content
    TRACKING = "tracking"         # Object/person tracking
    SEARCH = "search"             # Search for specific content
    METADATA = "metadata"         # Extract structured metadata
    COMPARISON = "comparison"     # Compare across cameras/times


@dataclass
class AnalysisIntent:
    """
    Parsed intent from user prompt.
    """
    
    mode: AnalysisMode
    """Primary analysis mode."""
    
    intricacy: IntricacyLevel
    """Required detail level."""
    
    query: str
    """Original user query."""
    
    extracted_entities: List[str] = field(default_factory=list)
    """Entities mentioned (e.g., 'red car', 'person in blue')."""
    
    time_references: List[Dict[str, Any]] = field(default_factory=list)
    """Time references extracted (e.g., 'at 10:30', 'in the last hour')."""
    
    location_references: List[str] = field(default_factory=list)
    """Location references (e.g., 'at entrance', 'camera 5')."""
    
    requires_cross_camera: bool = False
    """Whether analysis needs multiple cameras."""
    
    requires_temporal_range: bool = False
    """Whether analysis spans significant time."""
    
    confidence: float = 1.0
    """Confidence in intent parsing."""
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "mode": self.mode.value,
            "intricacy": self.intricacy.value,
            "query": self.query,
            "extracted_entities": self.extracted_entities,
            "time_references": self.time_references,
            "location_references": self.location_references,
            "requires_cross_camera": self.requires_cross_camera,
            "requires_temporal_range": self.requires_temporal_range,
            "confidence": self.confidence,
        }


@dataclass
class GridStrategy:
    """
    Strategy for grid construction based on intent analysis.
    """
    
    grid_size: int
    """NxN grid dimension (1-5)."""
    
    max_grids: int
    """Maximum grids to generate (enforces Max 5 rule)."""
    
    total_frames_target: int
    """Target number of frames to analyze."""
    
    batch_mode: bool = False
    """Whether to process in batches with state passing."""
    
    high_res_regions: List[Dict[str, Any]] = field(default_factory=list)
    """Regions requiring high-resolution cropping."""
    
    temporal_sampling: str = "uniform"
    """Sampling strategy: 'uniform', 'motion', 'dense_start', 'dense_end'."""
    
    priority_cameras: List[str] = field(default_factory=list)
    """Cameras to prioritize in multi-camera analysis."""
    
    intricacy_level: IntricacyLevel = IntricacyLevel.MEDIUM
    """Intricacy level for analysis."""
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "grid_size": self.grid_size,
            "max_grids": self.max_grids,
            "total_frames_target": self.total_frames_target,
            "batch_mode": self.batch_mode,
            "high_res_regions": self.high_res_regions,
            "temporal_sampling": self.temporal_sampling,
            "priority_cameras": self.priority_cameras,
            "intricacy_level": self.intricacy_level.value,
        }


class OrchestratorAgent:
    """
    Central orchestrator for video analysis requests.
    
    Responsibilities:
    - Parse user intent from natural language prompts
    - Evaluate intricacy requirements
    - Calculate optimal grid strategy
    - Route to appropriate sub-agents
    - Manage iterative analysis for complex queries
    """
    
    # Keywords for intent detection
    SUMMARY_KEYWORDS = [
        "summarize", "summary", "what happened", "overview", "describe",
        "tell me about", "what's going on", "what is happening",
    ]
    
    TRACKING_KEYWORDS = [
        "track", "follow", "where did", "where is", "find",
        "locate", "trace", "path of", "movement of",
    ]
    
    REASONING_KEYWORDS = [
        "how many", "count", "is there", "are there", "did",
        "was there", "when did", "what time", "who",
    ]
    
    SEARCH_KEYWORDS = [
        "search for", "look for", "find all", "any instances of",
        "show me", "detect",
    ]
    
    HIGH_INTRICACY_KEYWORDS = [
        "exactly", "precise", "specific", "detail", "zoom",
        "close up", "carefully", "thoroughly", "all instances",
        "license plate", "face", "text", "small",
    ]
    
    LOW_INTRICACY_KEYWORDS = [
        "quick", "brief", "general", "roughly", "approximately",
        "overview", "gist", "main",
    ]
    
    def __init__(self):
        """Initialize the orchestrator."""
        self.settings = get_settings()
        self.global_state = get_global_state()
        
        # Configuration
        self.max_grids_per_batch = 5  # PHI-4 API limit: max 5 images per request
        self.default_grid_size = self.settings.default_grid_size
        self.max_grid_size = self.settings.max_grid_size
    
    def parse_intent(
        self,
        prompt: str,
        session: Optional[SessionState] = None,
    ) -> AnalysisIntent:
        """
        Parse user prompt to extract intent.
        
        Args:
            prompt: User's natural language prompt.
            session: Optional session for context.
            
        Returns:
            Parsed AnalysisIntent.
        """
        prompt_lower = prompt.lower().strip()
        
        # Determine analysis mode
        mode = self._detect_mode(prompt_lower)
        
        # Determine intricacy level
        intricacy = self._evaluate_intricacy(prompt_lower)
        
        # Extract entities mentioned
        entities = self._extract_entities(prompt)
        
        # Extract time references
        time_refs = self._extract_time_references(prompt)
        
        # Extract location references
        location_refs = self._extract_location_references(prompt)
        
        # Determine if cross-camera analysis needed
        requires_cross = self._needs_cross_camera(prompt_lower, entities)
        
        # Determine if temporal range analysis needed
        requires_temporal = len(time_refs) > 0 or self._needs_temporal_range(prompt_lower)
        
        return AnalysisIntent(
            mode=mode,
            intricacy=intricacy,
            query=prompt,
            extracted_entities=entities,
            time_references=time_refs,
            location_references=location_refs,
            requires_cross_camera=requires_cross,
            requires_temporal_range=requires_temporal,
        )
    
    def _detect_mode(self, prompt: str) -> AnalysisMode:
        """Detect analysis mode from prompt."""
        # Check tracking first (most specific)
        if any(kw in prompt for kw in self.TRACKING_KEYWORDS):
            return AnalysisMode.TRACKING
        
        # Check search
        if any(kw in prompt for kw in self.SEARCH_KEYWORDS):
            return AnalysisMode.SEARCH
        
        # Check reasoning
        if any(kw in prompt for kw in self.REASONING_KEYWORDS):
            return AnalysisMode.REASONING
        
        # Check summary
        if any(kw in prompt for kw in self.SUMMARY_KEYWORDS):
            return AnalysisMode.SUMMARY
        
        # Default to reasoning for questions
        if "?" in prompt:
            return AnalysisMode.REASONING
        
        return AnalysisMode.SUMMARY
    
    def _evaluate_intricacy(self, prompt: str) -> IntricacyLevel:
        """Evaluate required intricacy level."""
        high_count = sum(1 for kw in self.HIGH_INTRICACY_KEYWORDS if kw in prompt)
        low_count = sum(1 for kw in self.LOW_INTRICACY_KEYWORDS if kw in prompt)
        
        if high_count > low_count:
            return IntricacyLevel.HIGH
        elif low_count > high_count:
            return IntricacyLevel.LOW
        
        # Check for counting queries (usually need high intricacy)
        if re.search(r'\bhow many\b|\bcount\b|\ball\b', prompt):
            return IntricacyLevel.HIGH
        
        return IntricacyLevel.MEDIUM
    
    def _extract_entities(self, prompt: str) -> List[str]:
        """Extract mentioned entities from prompt."""
        entities = []
        
        # Common entity patterns
        patterns = [
            # Color + vehicle patterns
            r'\b(red|blue|white|black|green|yellow|silver|gray|grey)\s+(car|truck|van|suv|vehicle|sedan|motorcycle|bike|bicycle)',
            # Person with attributes
            r'\b(person|man|woman|child|individual|guy|girl|lady|boy)\s+(in|with|wearing)\s+(\w+\s*\w*)',
            # Simple entity reference  
            r'\bthe\s+(car|truck|van|person|man|woman|guy|girl|lady)',
            # Service vehicles
            r'\b(delivery|police|fire|ambulance|mail|postal)\s+(truck|vehicle|car|van)',
            # Clothing color + person pattern (e.g., "blue shirt person", "red jacket man")
            r'\b(red|blue|white|black|green|yellow|gray|grey|orange|purple|pink|brown)\s+(shirt|jacket|coat|dress|pants|hat|cap)\s+(person|man|woman|individual|guy|girl)',
            # Person with clothing description
            r'\b(person|man|woman|individual|guy|girl|lady)\s+(wearing|in|with)\s+(a\s+)?(red|blue|white|black|green|yellow|gray|grey)\s+(shirt|jacket|coat|dress|pants|hat)',
            # Simple clothing pattern (e.g., "blue shirt individual")
            r'\b(blue|red|white|black|green|yellow)\s+shirt\s+(person|individual|man|woman)',
        ]
        
        for pattern in patterns:
            matches = re.findall(pattern, prompt, re.IGNORECASE)
            for match in matches:
                if isinstance(match, tuple):
                    # Clean up empty strings and join
                    cleaned = [m.strip() for m in match if m.strip()]
                    entities.append(" ".join(cleaned))
                else:
                    entities.append(match)
        
        # Also extract direct tracking targets from common phrasing
        # "track the X" or "track X" or "tracking X" or "find X"
        tracking_patterns = [
            r'\btrack(?:ing)?\s+(?:the\s+)?([a-zA-Z\s]+?)(?:\s+and\s|\s+in\s|\s+from\s|$|\s+across|\s+through)',
            r'\bfollow(?:ing)?\s+(?:the\s+)?([a-zA-Z\s]+?)(?:\s+and\s|\s+in\s|\s+from\s|$|\s+across|\s+through)',
            r'\bfind(?:ing)?\s+(?:the\s+)?([a-zA-Z\s]+?)(?:\s+and\s|\s+in\s|\s+from\s|$|\s+across|\s+through)',
            r'\blocate\s+(?:the\s+)?([a-zA-Z\s]+?)(?:\s+and\s|\s+in\s|\s+from\s|$|\s+across|\s+through)',
        ]
        
        for pattern in tracking_patterns:
            matches = re.findall(pattern, prompt, re.IGNORECASE)
            for match in matches:
                if isinstance(match, str) and len(match.strip()) > 2:
                    # Limit to reasonable entity length
                    entity_text = match.strip()[:50]
                    if entity_text and entity_text.lower() not in ['', 'movement', 'path', 'location']:
                        entities.append(entity_text)
        
        return list(set(entities))
    
    def _extract_time_references(self, prompt: str) -> List[Dict[str, Any]]:
        """Extract time references from prompt."""
        time_refs = []
        
        # Absolute time patterns
        time_pattern = r'\b(\d{1,2}):(\d{2})(?:\s*(am|pm))?\b'
        for match in re.finditer(time_pattern, prompt, re.IGNORECASE):
            hour = int(match.group(1))
            minute = int(match.group(2))
            meridiem = match.group(3)
            
            if meridiem and meridiem.lower() == "pm" and hour != 12:
                hour += 12
            
            time_refs.append({
                "type": "absolute",
                "hour": hour,
                "minute": minute,
                "raw": match.group(0),
            })
        
        # Relative time patterns
        relative_patterns = [
            (r'\b(\d+)\s*(minutes?|mins?)\s*ago\b', "minutes_ago"),
            (r'\b(\d+)\s*(hours?|hrs?)\s*ago\b', "hours_ago"),
            (r'\blast\s*(\d+)?\s*(minutes?|hours?)\b', "last_period"),
            (r'\brecently\b', "recent"),
            (r'\bearlier\b', "earlier"),
        ]
        
        for pattern, ref_type in relative_patterns:
            match = re.search(pattern, prompt, re.IGNORECASE)
            if match:
                time_refs.append({
                    "type": "relative",
                    "subtype": ref_type,
                    "raw": match.group(0),
                    "value": match.groups()[0] if match.groups() else None,
                })
        
        return time_refs
    
    def _extract_location_references(self, prompt: str) -> List[str]:
        """Extract location references from prompt."""
        locations = []
        
        # Camera references
        camera_pattern = r'\b(camera|cam)\s*(\d+|[a-z])\b'
        for match in re.finditer(camera_pattern, prompt, re.IGNORECASE):
            locations.append(f"camera_{match.group(2)}")
        
        # Location keywords
        location_keywords = [
            "entrance", "exit", "parking", "lobby", "hallway",
            "door", "gate", "loading dock", "reception",
        ]
        for loc in location_keywords:
            if loc in prompt.lower():
                locations.append(loc)
        
        return locations
    
    def _needs_cross_camera(self, prompt: str, entities: List[str]) -> bool:
        """Determine if cross-camera analysis is needed."""
        cross_indicators = [
            "where did", "where is", "track", "follow",
            "across", "between cameras", "multiple cameras",
            "left the", "entered", "exited",
        ]
        return any(ind in prompt for ind in cross_indicators)
    
    def _needs_temporal_range(self, prompt: str) -> bool:
        """Determine if temporal range analysis is needed."""
        temporal_indicators = [
            "between", "from", "until", "during",
            "throughout", "over time", "sequence",
        ]
        return any(ind in prompt for ind in temporal_indicators)
    
    def calculate_grid_strategy(
        self,
        intent: AnalysisIntent,
        total_keyframes: int,
        video_duration: float,
    ) -> GridStrategy:
        """
        Calculate optimal grid strategy based on intent.
        
        Args:
            intent: Parsed analysis intent.
            total_keyframes: Total available keyframes.
            video_duration: Video duration in seconds.
            
        Returns:
            Calculated GridStrategy.
        """
        # Determine grid size based on intricacy
        if intent.intricacy == IntricacyLevel.HIGH:
            grid_size = min(4, self.max_grid_size)  # 4x4 = 16 frames per grid
            temporal_sampling = "motion"  # Focus on motion frames
        elif intent.intricacy == IntricacyLevel.LOW:
            grid_size = 2  # 2x2 = 4 frames per grid
            temporal_sampling = "uniform"
        else:
            grid_size = 3  # 3x3 = 9 frames per grid
            temporal_sampling = "uniform"
        
        frames_per_grid = grid_size * grid_size
        
        # Calculate target frames based on mode
        if intent.mode == AnalysisMode.SUMMARY:
            # Summary needs fewer frames
            target_frames = min(total_keyframes, frames_per_grid * 2)
        elif intent.mode == AnalysisMode.TRACKING:
            # Tracking needs more frames
            target_frames = min(total_keyframes, frames_per_grid * 4)
        elif intent.mode == AnalysisMode.REASONING:
            # Reasoning varies by intricacy
            if intent.intricacy == IntricacyLevel.HIGH:
                target_frames = min(total_keyframes, frames_per_grid * 3)
            else:
                target_frames = min(total_keyframes, frames_per_grid * 2)
        else:
            target_frames = min(total_keyframes, frames_per_grid * 2)
        
        # Calculate number of grids needed
        grids_needed = (target_frames + frames_per_grid - 1) // frames_per_grid
        
        # Enforce Max 5 Grids rule
        if grids_needed > self.max_grids_per_batch:
            batch_mode = True
            max_grids = self.max_grids_per_batch
        else:
            batch_mode = False
            max_grids = grids_needed
        
        # Adjust temporal sampling for long videos
        if video_duration > 300:  # > 5 minutes
            if intent.mode == AnalysisMode.TRACKING:
                temporal_sampling = "motion"
            else:
                temporal_sampling = "uniform"
        
        return GridStrategy(
            grid_size=grid_size,
            max_grids=max_grids,
            total_frames_target=target_frames,
            batch_mode=batch_mode,
            temporal_sampling=temporal_sampling,
            intricacy_level=intent.intricacy,
        )
    
    def create_analysis_plan(
        self,
        prompt: str,
        video_id: str,
        cluster_id: str,
        camera_id: str,
        total_keyframes: int,
        video_duration: float,
        session: Optional[SessionState] = None,
    ) -> Dict[str, Any]:
        """
        Create a complete analysis plan from user prompt.
        
        Args:
            prompt: User's natural language prompt.
            video_id: Video to analyze.
            cluster_id: Cluster context.
            camera_id: Camera context.
            total_keyframes: Available keyframes.
            video_duration: Video duration.
            session: Optional session state.
            
        Returns:
            Analysis plan dict with intent, strategy, and routing.
        """
        # Parse intent
        intent = self.parse_intent(prompt, session)
        
        # Calculate strategy
        strategy = self.calculate_grid_strategy(
            intent,
            total_keyframes,
            video_duration,
        )
        
        # Determine which agents to invoke
        agents_to_invoke = self._plan_agent_routing(intent, strategy)
        
        # Get context from state
        context = {}
        if session:
            context["session_context"] = session.get_recent_context(max_items=3)
        
        # Get cluster pulse if available
        pulse = self.global_state.get_cluster_pulse(cluster_id)
        if pulse:
            context["cluster_pulse"] = pulse.summary
        
        return {
            "plan_id": f"plan_{int(time.time()*1000)}",
            "video_id": video_id,
            "cluster_id": cluster_id,
            "camera_id": camera_id,
            "intent": intent.to_dict(),
            "strategy": strategy.to_dict(),
            "agents": agents_to_invoke,
            "context": context,
            "created_at": time.time(),
        }
    
    def _plan_agent_routing(
        self,
        intent: AnalysisIntent,
        strategy: GridStrategy,
    ) -> List[Dict[str, Any]]:
        """Plan which agents to invoke and in what order."""
        agents = []
        
        # Always start with Visual Reasoning for analysis
        if intent.mode == AnalysisMode.SUMMARY:
            agents.append({
                "agent": "summarizer",
                "priority": 1,
                "config": {
                    "inject_cluster_pulse": True,
                    "inject_time_context": True,
                },
            })
        
        elif intent.mode == AnalysisMode.REASONING:
            agents.append({
                "agent": "visual_reasoning",
                "priority": 1,
                "config": {
                    "recursive": strategy.batch_mode,
                    "max_iterations": strategy.max_grids,
                },
            })
        
        elif intent.mode == AnalysisMode.TRACKING:
            # Context Scout first to determine search space
            agents.append({
                "agent": "context_scout",
                "priority": 1,
                "config": {
                    "entities": intent.extracted_entities,
                    "time_refs": intent.time_references,
                },
            })
            # Then Visual Reasoning
            agents.append({
                "agent": "visual_reasoning",
                "priority": 2,
                "config": {
                    "tracking_mode": True,
                    "entities": intent.extracted_entities,
                },
            })
            # Cartographer to update map after successful tracking
            agents.append({
                "agent": "cartographer",
                "priority": 3,
                "config": {
                    "update_on_success": True,
                },
            })
        
        elif intent.mode == AnalysisMode.SEARCH:
            agents.append({
                "agent": "context_scout",
                "priority": 1,
                "config": {
                    "search_mode": True,
                    "entities": intent.extracted_entities,
                },
            })
            agents.append({
                "agent": "visual_reasoning",
                "priority": 2,
                "config": {},
            })
        
        elif intent.mode == AnalysisMode.METADATA:
            agents.append({
                "agent": "summarizer",
                "priority": 1,
                "config": {
                    "metadata_mode": True,
                },
            })
        
        return agents    
    def plan_with_score_awareness(
        self,
        prompt: str,
        video_id: str,
        cluster_id: str,
        camera_id: str,
        total_keyframes: int,
        video_duration: float,
        video_score: Optional[CompositeScore] = None,
        session: Optional[SessionState] = None,
    ) -> Dict[str, Any]:
        """
        Create analysis plan with score-aware routing.
        
        High score videos get full PHI-4 multimodal analysis.
        Low score videos may get text-only summary or be skipped.
        
        Args:
            prompt: User's natural language prompt.
            video_id: Video to analyze.
            cluster_id: Cluster context.
            camera_id: Camera context.
            total_keyframes: Available keyframes.
            video_duration: Video duration.
            video_score: Optional composite score for routing decisions.
            session: Optional session state.
            
        Returns:
            Analysis plan dict with intent, strategy, routing, and cost optimization.
        """
        # Get base plan
        plan = self.create_analysis_plan(
            prompt=prompt,
            video_id=video_id,
            cluster_id=cluster_id,
            camera_id=camera_id,
            total_keyframes=total_keyframes,
            video_duration=video_duration,
            session=session,
        )
        
        if video_score is None:
            plan["score_aware"] = False
            plan["processing_tier"] = "full"
            return plan
        
        plan["score_aware"] = True
        plan["video_score"] = video_score.to_dict()
        
        # Determine processing tier based on score
        final_score = video_score.final_score
        tags = video_score.tags
        
        if final_score >= 0.7 or SignificanceTag.ANOMALOUS in tags:
            # High priority - full PHI-4 multimodal analysis
            plan["processing_tier"] = "full"
            plan["cost_note"] = "High significance - full visual analysis"
            
        elif final_score >= 0.4:
            # Medium priority - standard analysis
            plan["processing_tier"] = "standard"
            plan["cost_note"] = "Standard significance - normal processing"
            
        elif final_score >= 0.2:
            # Low priority - reduced analysis
            plan["processing_tier"] = "reduced"
            plan["cost_note"] = "Low significance - reduced grid count"
            # Reduce grid count for cost savings
            strategy = plan["strategy"]
            strategy["max_grids"] = min(2, strategy["max_grids"])
            strategy["total_frames_target"] = strategy["grid_size"] ** 2 * strategy["max_grids"]
            
        else:
            # Very low priority - text summary only or skip
            if SignificanceTag.BACKGROUND_NOISE in tags:
                plan["processing_tier"] = "skip"
                plan["cost_note"] = "Background noise only - recommend skipping"
                plan["skip_reason"] = "Video contains only background noise with no significant events"
            else:
                plan["processing_tier"] = "minimal"
                plan["cost_note"] = "Minimal significance - single grid analysis"
                strategy = plan["strategy"]
                strategy["max_grids"] = 1
                strategy["grid_size"] = 2
                strategy["total_frames_target"] = 4
        
        # Add score-based context hints for prompts
        plan["score_hints"] = self._generate_score_hints(video_score)
        
        return plan
    
    def _generate_score_hints(self, score: CompositeScore) -> List[str]:
        """Generate analysis hints based on score components."""
        hints = []
        
        components = score.components
        
        if components.peak_to_noise_ratio >= 3.0 and components.burst_density < 0.15:
            hints.append("Focus on identifying the isolated significant event")
        elif components.burst_density >= 0.3:
            hints.append("Summarize sustained activity patterns")
        
        if SignificanceTag.PATTERN_SHIFT in score.tags:
            hints.append("Note potential changes from baseline activity")
        
        if SignificanceTag.ANOMALOUS in score.tags:
            hints.append("Investigate unusual activity compared to historical patterns")
        
        return hints