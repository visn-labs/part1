"""
Summarizer Agent - Context-aware video summarization.

The Summarizer Agent:
1. Generates comprehensive video summaries
2. Injects cluster pulse context
3. Adds temporal context (time of day, weather if known)
4. Produces structured metadata extraction
5. Handles multi-video comparison summaries
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

from ..config import get_settings
from ..state.global_state import get_global_state, ClusterPulse
from ..utils.scoring import CompositeScore, SignificanceTag


class SummaryType(str, Enum):
    """Type of summary to generate."""
    NARRATIVE = "narrative"        # Story-like summary
    STRUCTURED = "structured"      # Bullet points with metadata
    TIMELINE = "timeline"          # Temporal sequence
    ACTIVITY = "activity"          # Focus on activities
    SECURITY = "security"          # Security-focused highlights


@dataclass
class VideoSummary:
    """
    Summary of a single video.
    """
    
    video_id: str
    """Video being summarized."""
    
    cluster_id: str
    """Cluster context."""
    
    camera_id: str
    """Source camera."""
    
    summary_type: SummaryType
    """Type of summary."""
    
    narrative: str = ""
    """Main narrative summary."""
    
    key_events: List[Dict[str, Any]] = field(default_factory=list)
    """Key events identified."""
    
    entities_observed: List[Dict[str, Any]] = field(default_factory=list)
    """Entities observed in video."""
    
    timeline: List[Dict[str, str]] = field(default_factory=list)
    """Timeline of events."""
    
    duration_analyzed: float = 0.0
    """Duration of video analyzed (seconds)."""
    
    keyframes_analyzed: int = 0
    """Number of keyframes analyzed."""
    
    context_used: Dict[str, Any] = field(default_factory=dict)
    """Context injected into analysis."""
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "video_id": self.video_id,
            "cluster_id": self.cluster_id,
            "camera_id": self.camera_id,
            "summary_type": self.summary_type.value,
            "narrative": self.narrative,
            "key_events": self.key_events,
            "entities_observed": self.entities_observed,
            "timeline": self.timeline,
            "duration_analyzed": self.duration_analyzed,
            "keyframes_analyzed": self.keyframes_analyzed,
            "context_used": self.context_used,
        }


@dataclass
class ContextualSummary:
    """
    Summary with rich contextual information.
    """
    
    summary: VideoSummary
    """Base video summary."""
    
    cluster_pulse: Optional[str] = None
    """Cluster pulse context."""
    
    time_of_day: str = ""
    """Time of day context (morning, afternoon, etc.)."""
    
    day_type: str = ""
    """Day type (weekday, weekend, holiday)."""
    
    weather_hint: str = ""
    """Weather hint if detectable."""
    
    anomalies: List[str] = field(default_factory=list)
    """Anomalies vs typical activity."""
    
    related_cameras: List[str] = field(default_factory=list)
    """Related cameras with activity."""
    
    def to_dict(self) -> Dict[str, Any]:
        result = self.summary.to_dict()
        result.update({
            "cluster_pulse": self.cluster_pulse,
            "time_of_day": self.time_of_day,
            "day_type": self.day_type,
            "weather_hint": self.weather_hint,
            "anomalies": self.anomalies,
            "related_cameras": self.related_cameras,
        })
        return result


class SummarizerAgent:
    """
    Agent for generating context-aware video summaries.
    
    Integrates:
    - Cluster pulse (typical activity patterns)
    - Temporal context (time of day, day type)
    - Environmental hints (weather, lighting)
    - Anomaly detection vs baseline
    """
    
    # Prompt templates
    NARRATIVE_SYSTEM = """You are an expert video surveillance analyst creating narrative summaries.
Generate a clear, professional summary that tells the story of what happened in the footage.

LOCATION CONTEXT: {cluster_pulse}
TIME CONTEXT: {time_context}

Structure your summary as:
1. Opening statement (what/where/when)
2. Key events in chronological order
3. Notable observations
4. Closing summary

Be precise with timestamps from the burned-in metadata."""

    STRUCTURED_SYSTEM = """You are an expert video surveillance analyst extracting structured information.
Analyze the footage and extract structured metadata.

LOCATION CONTEXT: {cluster_pulse}
TIME CONTEXT: {time_context}

Provide your analysis in these sections:
## KEY EVENTS
- Event 1: [timestamp] - description
- Event 2: [timestamp] - description

## ENTITIES OBSERVED
- Entity type: [count] observed, description

## ACTIVITY LEVEL
Rate overall activity: LOW | MEDIUM | HIGH

## SECURITY NOTES
Any security-relevant observations"""

    TIMELINE_SYSTEM = """You are an expert video surveillance analyst creating event timelines.
Create a precise timeline of events from the footage.

LOCATION CONTEXT: {cluster_pulse}
TIME CONTEXT: {time_context}

Format each event as:
[TIMESTAMP] - Event description

Include:
- All significant movements
- Object appearances/disappearances  
- Interactions between entities
- Environmental changes"""

    ACTIVITY_SYSTEM = """You are an expert activity analyst for video surveillance.
Analyze and categorize the activities observed in this footage.

LOCATION CONTEXT: {cluster_pulse}
TIME CONTEXT: {time_context}

Categorize activities:
- ROUTINE: Expected, normal activities
- NOTABLE: Interesting but not concerning
- CONCERNING: Potential security/safety issues

For each activity, note:
- Type of activity
- Participants (description)
- Duration
- Location in frame"""

    SECURITY_SYSTEM = """You are a security analyst reviewing surveillance footage.
Focus on security-relevant observations.

LOCATION CONTEXT: {cluster_pulse}
TIME CONTEXT: {time_context}

Evaluate:
1. ACCESS CONTROL: Who entered/exited, authorized areas
2. SUSPICIOUS BEHAVIOR: Loitering, unusual patterns
3. PROPERTY: Vehicles, packages, items
4. CROWD: Group formations, congestion
5. ANOMALIES: Anything unusual vs typical patterns

Rate threat level: NORMAL | ELEVATED | CONCERNING | CRITICAL"""

    def __init__(self):
        """Initialize the Summarizer Agent."""
        self.settings = get_settings()
        self.global_state = get_global_state()
    
    def get_temporal_context(
        self,
        timestamp: Optional[datetime] = None,
    ) -> Dict[str, str]:
        """
        Get temporal context for a timestamp.
        
        Args:
            timestamp: Time to analyze (default: now).
            
        Returns:
            Dict with time_of_day, day_type.
        """
        ts = timestamp or datetime.now()
        
        # Time of day
        hour = ts.hour
        if 5 <= hour < 9:
            time_of_day = "early morning"
        elif 9 <= hour < 12:
            time_of_day = "morning"
        elif 12 <= hour < 14:
            time_of_day = "midday"
        elif 14 <= hour < 17:
            time_of_day = "afternoon"
        elif 17 <= hour < 20:
            time_of_day = "evening"
        elif 20 <= hour < 23:
            time_of_day = "night"
        else:
            time_of_day = "late night"
        
        # Day type
        weekday = ts.weekday()
        if weekday < 5:
            day_type = "weekday"
        else:
            day_type = "weekend"
        
        return {
            "time_of_day": time_of_day,
            "day_type": day_type,
            "hour": hour,
            "formatted": ts.strftime("%A, %B %d at %I:%M %p"),
        }
    
    def get_cluster_context(
        self,
        cluster_id: str,
    ) -> Optional[ClusterPulse]:
        """Get cluster pulse context."""
        return self.global_state.get_cluster_pulse(cluster_id)
    
    def build_summary_prompt(
        self,
        summary_type: SummaryType,
        cluster_pulse: Optional[str],
        time_context: Dict[str, str],
        user_query: Optional[str] = None,
    ) -> Tuple[str, str]:
        """
        Build prompts for summary generation.
        
        Args:
            summary_type: Type of summary.
            cluster_pulse: Cluster context string.
            time_context: Temporal context.
            user_query: Optional specific user query.
            
        Returns:
            Tuple of (system_prompt, user_prompt).
        """
        # Format context strings
        pulse_str = cluster_pulse or "No specific location context available."
        time_str = f"{time_context['formatted']} ({time_context['time_of_day']}, {time_context['day_type']})"
        
        # Select template
        if summary_type == SummaryType.NARRATIVE:
            system = self.NARRATIVE_SYSTEM
        elif summary_type == SummaryType.STRUCTURED:
            system = self.STRUCTURED_SYSTEM
        elif summary_type == SummaryType.TIMELINE:
            system = self.TIMELINE_SYSTEM
        elif summary_type == SummaryType.ACTIVITY:
            system = self.ACTIVITY_SYSTEM
        elif summary_type == SummaryType.SECURITY:
            system = self.SECURITY_SYSTEM
        else:
            system = self.NARRATIVE_SYSTEM
        
        system_prompt = system.format(
            cluster_pulse=pulse_str,
            time_context=time_str,
        )
        
        # Build user prompt
        if user_query:
            user_prompt = f"Summarize this footage with focus on: {user_query}"
        else:
            user_prompt = "Analyze and summarize the footage shown in this grid."
        
        return system_prompt, user_prompt
    
    def create_video_summary(
        self,
        video_id: str,
        cluster_id: str,
        camera_id: str,
        summary_type: SummaryType = SummaryType.NARRATIVE,
        video_timestamp: Optional[datetime] = None,
    ) -> VideoSummary:
        """
        Create a new video summary object.
        
        Args:
            video_id: Video to summarize.
            cluster_id: Cluster context.
            camera_id: Camera source.
            summary_type: Type of summary.
            video_timestamp: Timestamp of video.
            
        Returns:
            VideoSummary object.
        """
        # Get contexts
        time_context = self.get_temporal_context(video_timestamp)
        cluster_pulse = self.get_cluster_context(cluster_id)
        
        summary = VideoSummary(
            video_id=video_id,
            cluster_id=cluster_id,
            camera_id=camera_id,
            summary_type=summary_type,
            context_used={
                "time_context": time_context,
                "cluster_pulse": cluster_pulse.summary if cluster_pulse else None,
            },
        )
        
        return summary
    
    def parse_summary_response(
        self,
        response: str,
        summary: VideoSummary,
    ) -> VideoSummary:
        """
        Parse model response into structured summary.
        
        Args:
            response: Model response text.
            summary: Summary object to populate.
            
        Returns:
            Updated VideoSummary.
        """
        summary.narrative = response
        
        # Extract key events (look for bullet points or numbered items)
        import re
        
        event_pattern = r'[-•]\s*\[?(\d{1,2}:\d{2}(?::\d{2})?)\]?\s*[-–:]\s*(.+?)(?=\n|$)'
        events = re.findall(event_pattern, response)
        for timestamp, description in events:
            summary.key_events.append({
                "timestamp": timestamp,
                "description": description.strip(),
            })
        
        # Extract entities
        entity_patterns = [
            (r'(\d+)\s*(persons?|people|individuals?)', 'person'),
            (r'(\d+)\s*(vehicles?|cars?|trucks?)', 'vehicle'),
        ]
        
        for pattern, entity_type in entity_patterns:
            match = re.search(pattern, response, re.IGNORECASE)
            if match:
                summary.entities_observed.append({
                    "type": entity_type,
                    "count": int(match.group(1)),
                    "description": match.group(0),
                })
        
        # Build timeline from events
        for event in summary.key_events:
            summary.timeline.append({
                "time": event["timestamp"],
                "event": event["description"],
            })
        
        return summary
    
    def create_contextual_summary(
        self,
        summary: VideoSummary,
        video_timestamp: Optional[datetime] = None,
    ) -> ContextualSummary:
        """
        Wrap video summary with rich context.
        
        Args:
            summary: Base video summary.
            video_timestamp: Video timestamp.
            
        Returns:
            ContextualSummary with full context.
        """
        time_context = self.get_temporal_context(video_timestamp)
        cluster_pulse = self.get_cluster_context(summary.cluster_id)
        
        contextual = ContextualSummary(
            summary=summary,
            cluster_pulse=cluster_pulse.summary if cluster_pulse else None,
            time_of_day=time_context["time_of_day"],
            day_type=time_context["day_type"],
        )
        
        # Detect anomalies if we have cluster pulse
        if cluster_pulse:
            contextual.anomalies = self._detect_anomalies(summary, cluster_pulse)
        
        return contextual
    
    def _detect_anomalies(
        self,
        summary: VideoSummary,
        pulse: ClusterPulse,
    ) -> List[str]:
        """Detect anomalies vs cluster baseline."""
        anomalies = []
        
        # Compare activity level
        # This is a simplified heuristic - in production would use more sophisticated comparison
        event_count = len(summary.key_events)
        
        if pulse.activity_level == "low" and event_count > 5:
            anomalies.append("Higher than typical activity for this location")
        elif pulse.activity_level == "high" and event_count < 2:
            anomalies.append("Lower than typical activity for this location")
        
        return anomalies
    
    def generate_comparison_summary(
        self,
        summaries: List[VideoSummary],
    ) -> Dict[str, Any]:
        """
        Generate a comparison across multiple video summaries.
        
        Args:
            summaries: List of summaries to compare.
            
        Returns:
            Comparison summary dict.
        """
        if not summaries:
            return {"error": "No summaries to compare"}
        
        comparison = {
            "video_count": len(summaries),
            "cameras": list(set(s.camera_id for s in summaries)),
            "total_events": sum(len(s.key_events) for s in summaries),
            "total_entities": {},
            "common_patterns": [],
            "differences": [],
        }
        
        # Aggregate entities
        for summary in summaries:
            for entity in summary.entities_observed:
                etype = entity["type"]
                if etype not in comparison["total_entities"]:
                    comparison["total_entities"][etype] = 0
                comparison["total_entities"][etype] += entity.get("count", 1)
        
        return comparison    
    def get_score_context_hints(
        self,
        score: Optional[CompositeScore],
    ) -> List[str]:
        """
        Generate natural language hints based on composite score for prompt injection.
        
        Uses score components to guide summary generation:
        - High Peak + Low Burst = "Sudden isolated event detected"
        - High Peak + High Burst = "Sustained high activity"
        - Anomalous Z-Score = "Pattern shift detected"
        
        Args:
            score: CompositeScore from video processing.
            
        Returns:
            List of context hints to inject into prompts.
        """
        if score is None:
            return []
        
        hints = []
        components = score.components
        
        # Analyze peak vs burst relationship
        high_peak = components.peak_to_noise_ratio >= 3.0
        low_burst = components.burst_density < 0.15
        high_burst = components.burst_density >= 0.3
        
        if high_peak and low_burst:
            hints.append(
                "ACTIVITY HINT: Video shows a sudden isolated event - focus on identifying "
                "the specific moment of significance rather than overall patterns."
            )
        elif high_peak and high_burst:
            hints.append(
                "ACTIVITY HINT: Video shows sustained high activity throughout - "
                "summarize the overall pattern and any escalations."
            )
        elif SignificanceTag.QUIET in score.tags:
            hints.append(
                "ACTIVITY HINT: Video shows minimal activity (background noise level) - "
                "note if this quietness is expected or unusual for the location."
            )
        
        # Anomaly hints
        if SignificanceTag.ANOMALOUS in score.tags:
            z_score = components.anomaly_z_score
            if z_score > 0:
                hints.append(
                    f"ANOMALY ALERT: Activity level is {abs(z_score):.1f} standard deviations "
                    f"ABOVE the historical baseline for this location. Investigate potential causes."
                )
            else:
                hints.append(
                    f"ANOMALY ALERT: Activity level is {abs(z_score):.1f} standard deviations "
                    f"BELOW the historical baseline for this location. Note unusual quietness."
                )
        
        # Pattern shift hints
        if SignificanceTag.PATTERN_SHIFT in score.tags:
            hints.append(
                "PATTERN SHIFT: This video may indicate a change in typical activity patterns. "
                "Note any environmental or behavioral changes that could explain the shift."
            )
        
        return hints
    
    def build_score_aware_prompt(
        self,
        summary_type: SummaryType,
        cluster_pulse: Optional[str],
        time_context: Dict[str, str],
        score: Optional[CompositeScore] = None,
        user_query: Optional[str] = None,
    ) -> Tuple[str, str]:
        """
        Build prompts with score-aware context injection.
        
        Args:
            summary_type: Type of summary.
            cluster_pulse: Cluster context string.
            time_context: Temporal context.
            score: Optional composite score for context hints.
            user_query: Optional specific user query.
            
        Returns:
            Tuple of (system_prompt, user_prompt).
        """
        # Get base prompts
        system_prompt, user_prompt = self.build_summary_prompt(
            summary_type=summary_type,
            cluster_pulse=cluster_pulse,
            time_context=time_context,
            user_query=user_query,
        )
        
        # Inject score-aware hints
        if score is not None:
            hints = self.get_score_context_hints(score)
            if hints:
                hint_block = "\n\n".join(hints)
                system_prompt = f"{system_prompt}\n\n{hint_block}"
        
        return system_prompt, user_prompt