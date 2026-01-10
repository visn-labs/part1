"""
Cluster Analyst Agent - Periodic cluster pulse generator.

The Cluster Analyst Agent:
1. Periodically synthesizes cluster activity summaries
2. Generates "pulse" reports for each cluster
3. Identifies patterns and anomalies
4. Maintains cluster baseline understanding
5. Updates global state with latest pulses
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple

from ..config import get_settings
from ..state.global_state import get_global_state, ClusterPulse
from ..state.memory import VisualMemory


@dataclass
class ClusterPulseReport:
    """
    Detailed cluster pulse report.
    """
    
    cluster_id: str
    """Cluster being analyzed."""
    
    generated_at: datetime
    """When this report was generated."""
    
    period_start: datetime
    """Start of analysis period."""
    
    period_end: datetime
    """End of analysis period."""
    
    summary: str
    """Human-readable summary."""
    
    activity_level: str = "normal"
    """Overall activity level."""
    
    camera_activity: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    """Per-camera activity breakdown."""
    
    entity_counts: Dict[str, int] = field(default_factory=dict)
    """Counts by entity type."""
    
    peak_times: List[str] = field(default_factory=list)
    """Peak activity times."""
    
    quiet_times: List[str] = field(default_factory=list)
    """Quiet periods."""
    
    patterns: List[str] = field(default_factory=list)
    """Identified patterns."""
    
    anomalies: List[str] = field(default_factory=list)
    """Anomalies detected."""
    
    recommendations: List[str] = field(default_factory=list)
    """Recommendations for attention."""
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "cluster_id": self.cluster_id,
            "generated_at": self.generated_at.isoformat(),
            "period_start": self.period_start.isoformat(),
            "period_end": self.period_end.isoformat(),
            "summary": self.summary,
            "activity_level": self.activity_level,
            "camera_activity": self.camera_activity,
            "entity_counts": self.entity_counts,
            "peak_times": self.peak_times,
            "quiet_times": self.quiet_times,
            "patterns": self.patterns,
            "anomalies": self.anomalies,
            "recommendations": self.recommendations,
        }
    
    def to_pulse(self) -> ClusterPulse:
        """Convert to ClusterPulse for global state."""
        return ClusterPulse(
            cluster_id=self.cluster_id,
            last_updated=self.generated_at,
            summary=self.summary,
            activity_level=self.activity_level,
            camera_states={
                cam: data.get("status", "unknown")
                for cam, data in self.camera_activity.items()
            },
            recent_events=[],  # Simplified from full report
            patterns=self.patterns,
        )


class ClusterAnalystAgent:
    """
    Agent that periodically analyzes clusters and generates pulse reports.
    
    Responsibilities:
    - Aggregate visual memory into cluster summaries
    - Identify activity patterns (peak/quiet times)
    - Detect anomalies from baseline
    - Generate human-readable summaries
    - Update global state with pulses
    """
    
    # Activity level thresholds
    ACTIVITY_THRESHOLDS = {
        "very_low": 0.1,
        "low": 0.3,
        "normal": 0.7,
        "high": 0.9,
        "very_high": 1.0,
    }
    
    def __init__(self):
        """Initialize the Cluster Analyst Agent."""
        self.settings = get_settings()
        self.global_state = get_global_state()
        
        # Historical baselines per cluster
        self.baselines: Dict[str, Dict[str, Any]] = {}
        
        # Last analysis times
        self.last_analysis: Dict[str, datetime] = {}
    
    def analyze_cluster(
        self,
        cluster_id: str,
        period_hours: float = 1.0,
        end_time: Optional[datetime] = None,
    ) -> ClusterPulseReport:
        """
        Analyze a cluster and generate a pulse report.
        
        Args:
            cluster_id: Cluster to analyze.
            period_hours: Analysis period in hours.
            end_time: End of period (default: now).
            
        Returns:
            ClusterPulseReport.
        """
        end = end_time or datetime.now()
        start = end - timedelta(hours=period_hours)
        
        # Get visual memory entries for this cluster in period
        memory = self.global_state.visual_memory
        entries = memory.query_by_cluster(
            cluster_id,
            start_time=start.isoformat(),
            end_time=end.isoformat(),
        )
        
        # Analyze camera activity
        camera_activity = self._analyze_camera_activity(entries)
        
        # Count entities
        entity_counts = self._count_entities(entries)
        
        # Identify peak/quiet times
        peak_times, quiet_times = self._identify_activity_patterns(entries, start, end)
        
        # Calculate overall activity level
        activity_level = self._calculate_activity_level(entries, period_hours)
        
        # Detect patterns
        patterns = self._detect_patterns(entries, camera_activity)
        
        # Detect anomalies
        anomalies = self._detect_anomalies(cluster_id, entries, activity_level)
        
        # Generate summary
        summary = self._generate_summary(
            cluster_id,
            activity_level,
            entity_counts,
            patterns,
            anomalies,
        )
        
        # Generate recommendations
        recommendations = self._generate_recommendations(
            activity_level,
            anomalies,
            camera_activity,
        )
        
        report = ClusterPulseReport(
            cluster_id=cluster_id,
            generated_at=datetime.now(),
            period_start=start,
            period_end=end,
            summary=summary,
            activity_level=activity_level,
            camera_activity=camera_activity,
            entity_counts=entity_counts,
            peak_times=peak_times,
            quiet_times=quiet_times,
            patterns=patterns,
            anomalies=anomalies,
            recommendations=recommendations,
        )
        
        # Update global state
        pulse = report.to_pulse()
        self.global_state.set_cluster_pulse(pulse)
        
        # Update baseline
        self._update_baseline(cluster_id, report)
        
        # Record analysis time
        self.last_analysis[cluster_id] = datetime.now()
        
        return report
    
    def _analyze_camera_activity(
        self,
        entries: List,
    ) -> Dict[str, Dict[str, Any]]:
        """Analyze activity per camera."""
        camera_activity = {}
        
        for entry in entries:
            cam = entry.camera_id
            if cam not in camera_activity:
                camera_activity[cam] = {
                    "observation_count": 0,
                    "entity_types": set(),
                    "status": "active",
                    "last_activity": None,
                }
            
            camera_activity[cam]["observation_count"] += 1
            camera_activity[cam]["entity_types"].update(entry.entities)
            
            if (camera_activity[cam]["last_activity"] is None or 
                entry.timestamp > camera_activity[cam]["last_activity"]):
                camera_activity[cam]["last_activity"] = entry.timestamp
        
        # Convert sets to lists for serialization
        for cam in camera_activity:
            camera_activity[cam]["entity_types"] = list(
                camera_activity[cam]["entity_types"]
            )
        
        return camera_activity
    
    def _count_entities(
        self,
        entries: List,
    ) -> Dict[str, int]:
        """Count entities by type."""
        counts = {}
        
        for entry in entries:
            for entity in entry.entities:
                counts[entity] = counts.get(entity, 0) + 1
        
        return counts
    
    def _identify_activity_patterns(
        self,
        entries: List,
        start: datetime,
        end: datetime,
    ) -> Tuple[List[str], List[str]]:
        """Identify peak and quiet times."""
        # Bucket by hour
        hourly_counts = {}
        
        for entry in entries:
            try:
                ts = datetime.fromisoformat(entry.timestamp)
                hour_key = ts.strftime("%H:00")
                hourly_counts[hour_key] = hourly_counts.get(hour_key, 0) + 1
            except (ValueError, AttributeError):
                continue
        
        if not hourly_counts:
            return [], []
        
        avg_count = sum(hourly_counts.values()) / len(hourly_counts)
        
        peak_times = [
            hour for hour, count in hourly_counts.items()
            if count > avg_count * 1.5
        ]
        
        quiet_times = [
            hour for hour, count in hourly_counts.items()
            if count < avg_count * 0.5
        ]
        
        return sorted(peak_times), sorted(quiet_times)
    
    def _calculate_activity_level(
        self,
        entries: List,
        period_hours: float,
    ) -> str:
        """Calculate overall activity level."""
        # Normalize observations per hour
        obs_per_hour = len(entries) / period_hours if period_hours > 0 else 0
        
        # Simple thresholding (adjust based on your baseline)
        if obs_per_hour < 5:
            return "very_low"
        elif obs_per_hour < 15:
            return "low"
        elif obs_per_hour < 50:
            return "normal"
        elif obs_per_hour < 100:
            return "high"
        else:
            return "very_high"
    
    def _detect_patterns(
        self,
        entries: List,
        camera_activity: Dict[str, Dict[str, Any]],
    ) -> List[str]:
        """Detect activity patterns."""
        patterns = []
        
        # Check for camera concentration
        if camera_activity:
            max_cam = max(
                camera_activity.items(),
                key=lambda x: x[1]["observation_count"],
            )
            total_obs = sum(c["observation_count"] for c in camera_activity.values())
            
            if total_obs > 0:
                concentration = max_cam[1]["observation_count"] / total_obs
                if concentration > 0.5:
                    patterns.append(
                        f"Activity concentrated at camera {max_cam[0]} "
                        f"({concentration:.0%} of observations)"
                    )
        
        # Check for entity patterns
        entity_counts = self._count_entities(entries)
        if entity_counts:
            dominant_entity = max(entity_counts.items(), key=lambda x: x[1])
            patterns.append(
                f"Primary entity type: {dominant_entity[0]} "
                f"({dominant_entity[1]} observations)"
            )
        
        return patterns
    
    def _detect_anomalies(
        self,
        cluster_id: str,
        entries: List,
        current_activity: str,
    ) -> List[str]:
        """Detect anomalies from baseline."""
        anomalies = []
        
        # Compare to baseline if available
        baseline = self.baselines.get(cluster_id)
        if baseline:
            baseline_activity = baseline.get("typical_activity", "normal")
            
            activity_levels = ["very_low", "low", "normal", "high", "very_high"]
            current_idx = activity_levels.index(current_activity)
            baseline_idx = activity_levels.index(baseline_activity)
            
            diff = abs(current_idx - baseline_idx)
            if diff >= 2:
                direction = "higher" if current_idx > baseline_idx else "lower"
                anomalies.append(
                    f"Activity significantly {direction} than typical "
                    f"({current_activity} vs typical {baseline_activity})"
                )
        
        # Check for unusual entities
        entity_counts = self._count_entities(entries)
        for entity, count in entity_counts.items():
            if baseline and entity not in baseline.get("typical_entities", []):
                anomalies.append(f"Unusual entity type observed: {entity}")
        
        return anomalies
    
    def _generate_summary(
        self,
        cluster_id: str,
        activity_level: str,
        entity_counts: Dict[str, int],
        patterns: List[str],
        anomalies: List[str],
    ) -> str:
        """Generate human-readable summary."""
        parts = []
        
        # Activity level statement
        activity_descriptions = {
            "very_low": "very quiet with minimal activity",
            "low": "relatively quiet",
            "normal": "experiencing typical activity levels",
            "high": "busier than usual",
            "very_high": "experiencing high activity levels",
        }
        parts.append(
            f"Cluster {cluster_id} is {activity_descriptions.get(activity_level, 'active')}."
        )
        
        # Entity summary
        if entity_counts:
            top_entities = sorted(
                entity_counts.items(),
                key=lambda x: x[1],
                reverse=True,
            )[:3]
            entity_str = ", ".join(
                f"{count} {etype}" for etype, count in top_entities
            )
            parts.append(f"Primary observations: {entity_str}.")
        
        # Pattern highlights
        if patterns:
            parts.append(f"Notable pattern: {patterns[0]}")
        
        # Anomaly warning
        if anomalies:
            parts.append(f"⚠️ Anomaly detected: {anomalies[0]}")
        
        return " ".join(parts)
    
    def _generate_recommendations(
        self,
        activity_level: str,
        anomalies: List[str],
        camera_activity: Dict[str, Dict[str, Any]],
    ) -> List[str]:
        """Generate recommendations."""
        recommendations = []
        
        # High activity recommendations
        if activity_level in ["high", "very_high"]:
            recommendations.append("Consider reviewing footage for unusual events")
        
        # Anomaly recommendations
        if anomalies:
            recommendations.append("Investigate detected anomalies")
        
        # Inactive camera recommendations
        for cam, data in camera_activity.items():
            if data["observation_count"] == 0:
                recommendations.append(f"Check camera {cam} - no recent activity")
        
        return recommendations
    
    def _update_baseline(
        self,
        cluster_id: str,
        report: ClusterPulseReport,
    ) -> None:
        """Update baseline with new observations."""
        if cluster_id not in self.baselines:
            self.baselines[cluster_id] = {
                "typical_activity": report.activity_level,
                "typical_entities": list(report.entity_counts.keys()),
                "samples": 1,
            }
        else:
            # Rolling update
            baseline = self.baselines[cluster_id]
            baseline["samples"] += 1
            
            # Only update typical activity if we have enough samples
            if baseline["samples"] >= 5:
                # Simple mode calculation would go here
                pass
            
            # Update typical entities
            for entity in report.entity_counts.keys():
                if entity not in baseline["typical_entities"]:
                    baseline["typical_entities"].append(entity)
    
    def get_all_pulses(self) -> Dict[str, ClusterPulse]:
        """Get all current cluster pulses."""
        return {
            cluster_id: self.global_state.get_cluster_pulse(cluster_id)
            for cluster_id in self.global_state.cluster_pulses.keys()
        }
    
    def should_analyze(
        self,
        cluster_id: str,
        min_interval_minutes: float = 30.0,
    ) -> bool:
        """Check if cluster should be analyzed."""
        last = self.last_analysis.get(cluster_id)
        if not last:
            return True
        
        elapsed = (datetime.now() - last).total_seconds() / 60
        return elapsed >= min_interval_minutes
    
    def analyze_all_clusters(
        self,
        min_interval_minutes: float = 30.0,
        period_hours: float = 1.0,
    ) -> List[ClusterPulseReport]:
        """
        Analyze all registered clusters that need updating.
        
        Args:
            min_interval_minutes: Minimum time between analyses.
            period_hours: Analysis period.
            
        Returns:
            List of generated reports.
        """
        reports = []
        
        # Get all registered clusters
        registered = list(self.global_state.clusters.keys())
        
        for cluster_id in registered:
            if self.should_analyze(cluster_id, min_interval_minutes):
                try:
                    report = self.analyze_cluster(cluster_id, period_hours)
                    reports.append(report)
                except Exception as e:
                    # Log error but continue with other clusters
                    print(f"Error analyzing cluster {cluster_id}: {e}")
        
        return reports
