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
from ..utils.scoring import CompositeScore, SignificanceTag, ClusterStatistics


@dataclass
class ZScoreHistory:
    """Track Z-Score over time for pattern shift detection."""
    
    cluster_id: str
    """Cluster being tracked."""
    
    z_scores: List[Tuple[datetime, float]] = field(default_factory=list)
    """List of (timestamp, z_score) tuples."""
    
    pattern_shift_detected: bool = False
    """Whether a sustained pattern shift has been detected."""
    
    shift_detected_at: Optional[datetime] = None
    """When the pattern shift was first detected."""
    
    def add_score(self, timestamp: datetime, z_score: float) -> None:
        """Add a new Z-score observation."""
        self.z_scores.append((timestamp, z_score))
        # Keep only last 48 hours of data
        cutoff = datetime.now() - timedelta(hours=48)
        self.z_scores = [(t, z) for t, z in self.z_scores if t > cutoff]
    
    def check_pattern_shift(self, threshold_hours: float = 24.0, z_threshold: float = 2.0) -> Optional[str]:
        """
        Check if Z-score has been consistently high for the threshold period.
        
        Returns:
            Pattern shift message if detected, None otherwise.
        """
        if len(self.z_scores) < 10:
            return None
        
        cutoff = datetime.now() - timedelta(hours=threshold_hours)
        recent_scores = [(t, z) for t, z in self.z_scores if t > cutoff]
        
        if len(recent_scores) < 5:
            return None
        
        # Check if majority of recent scores are above threshold
        high_count = sum(1 for _, z in recent_scores if abs(z) >= z_threshold)
        ratio = high_count / len(recent_scores)
        
        if ratio >= 0.7:  # 70% of observations above threshold
            avg_z = sum(z for _, z in recent_scores) / len(recent_scores)
            if not self.pattern_shift_detected:
                self.pattern_shift_detected = True
                self.shift_detected_at = datetime.now()
            
            if avg_z > 0:
                return (
                    f"PATTERN SHIFT ALERT: Activity has been consistently elevated "
                    f"({high_count}/{len(recent_scores)} observations above baseline) "
                    f"for the past {threshold_hours:.0f} hours. This may indicate a "
                    f"permanent change in traffic patterns, not just a busy period."
                )
            else:
                return (
                    f"PATTERN SHIFT ALERT: Activity has been consistently reduced "
                    f"({high_count}/{len(recent_scores)} observations below baseline) "
                    f"for the past {threshold_hours:.0f} hours. Investigate potential causes."
                )
        else:
            self.pattern_shift_detected = False
            self.shift_detected_at = None
            return None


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
        
        # Z-Score history tracking for pattern shift detection
        self.z_score_history: Dict[str, ZScoreHistory] = {}
        
        # Cluster statistics for scoring context
        self.cluster_stats: Dict[str, ClusterStatistics] = {}
        
        # Last analysis times
        self.last_analysis: Dict[str, datetime] = {}
    
    def get_cluster_statistics(self, cluster_id: str) -> Optional[ClusterStatistics]:
        """
        Get historical statistics for a cluster for use in scoring.
        
        Args:
            cluster_id: Cluster identifier.
            
        Returns:
            ClusterStatistics if available, None otherwise.
        """
        return self.cluster_stats.get(cluster_id)
    
    def update_cluster_statistics(
        self,
        cluster_id: str,
        score: CompositeScore,
    ) -> None:
        """
        Update cluster statistics with a new video score.
        
        Uses exponential moving average for stability.
        
        Args:
            cluster_id: Cluster identifier.
            score: Composite score from video processing.
        """
        mean_motion = score.components.mean_motion
        
        if cluster_id not in self.cluster_stats:
            self.cluster_stats[cluster_id] = ClusterStatistics(
                cluster_id=cluster_id,
                historical_mean=mean_motion,
                historical_std=1.0,
                sample_count=1,
            )
        else:
            stats = self.cluster_stats[cluster_id]
            n = stats.sample_count
            alpha = 0.1  # EMA smoothing factor
            
            # Update mean with EMA
            new_mean = alpha * mean_motion + (1 - alpha) * stats.historical_mean
            
            # Update std with EMA (simplified)
            deviation = abs(mean_motion - stats.historical_mean)
            new_std = alpha * deviation + (1 - alpha) * stats.historical_std
            
            stats.historical_mean = new_mean
            stats.historical_std = max(new_std, 0.1)  # Prevent zero std
            stats.sample_count = n + 1
        
        # Track Z-score for pattern shift detection
        if cluster_id not in self.z_score_history:
            self.z_score_history[cluster_id] = ZScoreHistory(cluster_id=cluster_id)
        
        self.z_score_history[cluster_id].add_score(
            datetime.now(),
            score.components.anomaly_z_score,
        )
    
    def check_pattern_shift(self, cluster_id: str) -> Optional[str]:
        """
        Check if cluster shows a sustained pattern shift.
        
        Args:
            cluster_id: Cluster to check.
            
        Returns:
            Alert message if pattern shift detected, None otherwise.
        """
        history = self.z_score_history.get(cluster_id)
        if history is None:
            return None
        return history.check_pattern_shift()
    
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
        """
        Generate a meaningful, crisp yet rich summary of cluster activity.
        
        The summary should convey:
        - Overall cluster state at a glance
        - Key activity highlights
        - Notable patterns or changes
        - Any concerns requiring attention
        """
        summary_parts = []
        
        # PART 1: Activity State - concise headline
        activity_states = {
            "very_low": "quiet",
            "low": "calm", 
            "normal": "typical",
            "high": "active",
            "very_high": "busy",
        }
        state = activity_states.get(activity_level, "active")
        
        # PART 2: Entity highlights - what's happening
        if entity_counts:
            total_observations = sum(entity_counts.values())
            top_entities = sorted(entity_counts.items(), key=lambda x: x[1], reverse=True)[:3]
            
            if total_observations > 0:
                # Calculate dominant entity percentage
                top_entity, top_count = top_entities[0]
                dominance = top_count / total_observations
                
                if dominance > 0.6:
                    # One entity type dominates
                    summary_parts.append(
                        f"**{cluster_id}**: {state.capitalize()} period with {top_entity}-dominated activity "
                        f"({total_observations} observations)."
                    )
                else:
                    # Mixed activity
                    entity_str = ", ".join(f"{e[0]}" for e in top_entities[:2])
                    summary_parts.append(
                        f"**{cluster_id}**: {state.capitalize()} with mixed activity "
                        f"({entity_str}; {total_observations} total observations)."
                    )
            else:
                summary_parts.append(f"**{cluster_id}**: {state.capitalize()}, no significant activity recorded.")
        else:
            summary_parts.append(f"**{cluster_id}**: {state.capitalize()} monitoring period, minimal detections.")
        
        # PART 3: Pattern insight - add value with pattern recognition
        if patterns:
            # Find most interesting pattern
            pattern_text = patterns[0]
            # Extract the key insight without redundancy
            if "concentrated" in pattern_text.lower():
                summary_parts.append("Activity concentrated in specific zones.")
            elif "primary entity" in pattern_text.lower():
                # Skip - already covered in entity highlights
                pass
            else:
                summary_parts.append(pattern_text.split("(")[0].strip() + ".")
        
        # PART 4: Anomaly alert - critical info last
        if anomalies:
            anomaly_text = anomalies[0]
            if "significantly" in anomaly_text.lower():
                # Activity deviation
                if "higher" in anomaly_text.lower():
                    summary_parts.append("⚠️ Activity above baseline - review recommended.")
                else:
                    summary_parts.append("⚠️ Activity below baseline - verify camera coverage.")
            elif "unusual entity" in anomaly_text.lower():
                summary_parts.append(f"⚠️ {anomaly_text}")
        
        # PART 5: Pattern shift alert (if detected)
        shift_alert = self.check_pattern_shift(cluster_id)
        if shift_alert:
            summary_parts.append(f"\n🔄 {shift_alert}")
        
        return " ".join(summary_parts)
    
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
