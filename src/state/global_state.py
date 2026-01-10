"""
Global state singleton for application-wide state management.

Provides a centralized state object that persists across all
user sessions and API requests.
"""
from __future__ import annotations

import time
import threading
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set

from .session import SessionManager, get_session_manager
from .memory import VisualMemory


@dataclass
class ClusterPulse:
    """
    High-level summary of activity in a cluster over recent hours.
    
    Updated periodically by the Cluster Analyst Agent.
    """
    
    cluster_id: str
    """Cluster this pulse describes."""
    
    period_start: float
    """Start of analysis period (timestamp)."""
    
    period_end: float
    """End of analysis period (timestamp)."""
    
    summary: str
    """Natural language summary of cluster activity."""
    
    activity_level: str
    """Activity level: 'quiet', 'normal', 'busy', 'unusual'."""
    
    key_events: List[Dict[str, Any]] = field(default_factory=list)
    """Notable events during this period."""
    
    anomalies: List[Dict[str, Any]] = field(default_factory=list)
    """Detected anomalies."""
    
    active_cameras: List[str] = field(default_factory=list)
    """Cameras with activity during period."""
    
    top_entities: Dict[str, int] = field(default_factory=dict)
    """Most frequently observed entities."""
    
    generated_at: float = field(default_factory=time.time)
    """When this pulse was generated."""
    
    confidence: float = 1.0
    """Confidence in this pulse (0-1)."""
    
    def to_dict(self) -> Dict[str, Any]:
        """Serialize to dictionary."""
        return {
            "cluster_id": self.cluster_id,
            "period_start": self.period_start,
            "period_end": self.period_end,
            "summary": self.summary,
            "activity_level": self.activity_level,
            "key_events": self.key_events,
            "anomalies": self.anomalies,
            "active_cameras": self.active_cameras,
            "top_entities": self.top_entities,
            "generated_at": self.generated_at,
            "confidence": self.confidence,
        }
    
    @property
    def age_seconds(self) -> float:
        """Age of this pulse in seconds."""
        return time.time() - self.generated_at
    
    @property
    def is_stale(self) -> bool:
        """Check if pulse is stale (older than 6 hours)."""
        return self.age_seconds > 6 * 3600


class GlobalState:
    """
    Application-wide global state singleton.
    
    Manages:
    - Session management
    - Visual memory (shared across sessions)
    - Cluster pulses (holographic memory)
    - Active video processing state
    - System health metrics
    """
    
    _instance: Optional['GlobalState'] = None
    _lock: threading.Lock = threading.Lock()
    
    def __new__(cls) -> 'GlobalState':
        """Singleton pattern implementation."""
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
                    cls._instance._initialized = False
        return cls._instance
    
    def __init__(self):
        """Initialize global state (only once)."""
        if self._initialized:
            return
        
        self._initialized = True
        
        # Session management
        self.session_manager: SessionManager = get_session_manager()
        
        # Visual memory (shared)
        self.visual_memory: VisualMemory = VisualMemory(
            max_entries=1000,
            retention_hours=48.0,
        )
        
        # Cluster pulses (holographic memory)
        self._cluster_pulses: Dict[str, ClusterPulse] = {}
        
        # Active video processing
        self._active_processes: Dict[str, Dict[str, Any]] = {}
        
        # Registered clusters and cameras
        self._registered_clusters: Dict[str, Dict[str, Any]] = {}
        self._registered_cameras: Dict[str, Dict[str, Any]] = {}
        
        # Living map data (will be populated by topology module)
        self._living_map: Optional[Any] = None
        
        # System metrics
        self._metrics: Dict[str, Any] = {
            "startup_time": time.time(),
            "videos_processed": 0,
            "queries_answered": 0,
            "grids_generated": 0,
            "api_calls": 0,
        }
        
        # Locks for thread safety
        self._pulse_lock = threading.Lock()
        self._process_lock = threading.Lock()
    
    # =========================================================================
    # Cluster Management
    # =========================================================================
    
    def register_cluster(
        self,
        cluster_id: str,
        name: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Register a cluster in the system."""
        self._registered_clusters[cluster_id] = {
            "cluster_id": cluster_id,
            "name": name,
            "metadata": metadata or {},
            "registered_at": time.time(),
            "cameras": [],
        }
    
    def register_camera(
        self,
        camera_id: str,
        cluster_id: str,
        name: str,
        location: Optional[Dict[str, Any]] = None,
        camera_type: str = "fixed",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Register a camera under a cluster."""
        camera_info = {
            "camera_id": camera_id,
            "cluster_id": cluster_id,
            "name": name,
            "location": location or {},
            "type": camera_type,
            "status": "active",
            "metadata": metadata or {},
            "registered_at": time.time(),
        }
        
        self._registered_cameras[camera_id] = camera_info
        
        # Add to cluster's camera list
        if cluster_id in self._registered_clusters:
            if camera_id not in self._registered_clusters[cluster_id]["cameras"]:
                self._registered_clusters[cluster_id]["cameras"].append(camera_id)
    
    def get_cluster(self, cluster_id: str) -> Optional[Dict[str, Any]]:
        """Get cluster information."""
        return self._registered_clusters.get(cluster_id)
    
    def get_camera(self, camera_id: str) -> Optional[Dict[str, Any]]:
        """Get camera information."""
        return self._registered_cameras.get(camera_id)
    
    def list_clusters(self) -> List[Dict[str, Any]]:
        """List all registered clusters."""
        return list(self._registered_clusters.values())
    
    def list_cameras(self, cluster_id: Optional[str] = None) -> List[Dict[str, Any]]:
        """List cameras, optionally filtered by cluster."""
        cameras = list(self._registered_cameras.values())
        if cluster_id:
            cameras = [c for c in cameras if c["cluster_id"] == cluster_id]
        return cameras
    
    # =========================================================================
    # Cluster Pulse Management
    # =========================================================================
    
    def set_cluster_pulse(self, pulse: ClusterPulse) -> None:
        """Update or set a cluster's pulse."""
        with self._pulse_lock:
            self._cluster_pulses[pulse.cluster_id] = pulse
    
    def get_cluster_pulse(self, cluster_id: str) -> Optional[ClusterPulse]:
        """Get the current pulse for a cluster."""
        with self._pulse_lock:
            return self._cluster_pulses.get(cluster_id)
    
    def get_all_pulses(self) -> List[ClusterPulse]:
        """Get all cluster pulses."""
        with self._pulse_lock:
            return list(self._cluster_pulses.values())
    
    def get_pulse_context(self, cluster_id: str) -> str:
        """Get pulse as context string for prompt injection."""
        pulse = self.get_cluster_pulse(cluster_id)
        
        if not pulse:
            return f"No recent activity summary available for cluster '{cluster_id}'."
        
        if pulse.is_stale:
            staleness = f"(Note: This summary is {pulse.age_seconds / 3600:.1f} hours old)"
        else:
            staleness = ""
        
        return f"""Cluster Activity Summary {staleness}:
- Activity Level: {pulse.activity_level}
- Summary: {pulse.summary}
- Key Events: {len(pulse.key_events)} notable events
- Active Cameras: {', '.join(pulse.active_cameras) or 'None recorded'}
"""
    
    # =========================================================================
    # Active Process Tracking
    # =========================================================================
    
    def start_process(
        self,
        process_id: str,
        process_type: str,
        video_id: str,
        cluster_id: str,
        camera_id: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Register an active process."""
        with self._process_lock:
            self._active_processes[process_id] = {
                "process_id": process_id,
                "type": process_type,
                "video_id": video_id,
                "cluster_id": cluster_id,
                "camera_id": camera_id,
                "status": "running",
                "started_at": time.time(),
                "metadata": metadata or {},
            }
    
    def complete_process(
        self,
        process_id: str,
        result: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Mark a process as complete."""
        with self._process_lock:
            if process_id in self._active_processes:
                self._active_processes[process_id]["status"] = "complete"
                self._active_processes[process_id]["completed_at"] = time.time()
                self._active_processes[process_id]["result"] = result
    
    def fail_process(
        self,
        process_id: str,
        error: str,
    ) -> None:
        """Mark a process as failed."""
        with self._process_lock:
            if process_id in self._active_processes:
                self._active_processes[process_id]["status"] = "failed"
                self._active_processes[process_id]["failed_at"] = time.time()
                self._active_processes[process_id]["error"] = error
    
    def get_active_processes(
        self,
        cluster_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Get active processes, optionally filtered by cluster."""
        with self._process_lock:
            processes = [
                p for p in self._active_processes.values()
                if p["status"] == "running"
            ]
            if cluster_id:
                processes = [p for p in processes if p["cluster_id"] == cluster_id]
            return processes
    
    # =========================================================================
    # Living Map Access
    # =========================================================================
    
    def set_living_map(self, living_map: Any) -> None:
        """Set the living map instance."""
        self._living_map = living_map
    
    def get_living_map(self) -> Optional[Any]:
        """Get the living map instance."""
        return self._living_map
    
    # =========================================================================
    # Metrics
    # =========================================================================
    
    def increment_metric(self, metric_name: str, amount: int = 1) -> None:
        """Increment a metric counter."""
        if metric_name in self._metrics:
            self._metrics[metric_name] += amount
    
    def get_metrics(self) -> Dict[str, Any]:
        """Get all metrics."""
        return {
            **self._metrics,
            "uptime_seconds": time.time() - self._metrics["startup_time"],
            "active_sessions": self.session_manager.active_session_count,
            "visual_memory_entries": len(self.visual_memory._entries),
            "cluster_pulses": len(self._cluster_pulses),
            "active_processes": len([
                p for p in self._active_processes.values()
                if p["status"] == "running"
            ]),
        }
    
    # =========================================================================
    # Cleanup
    # =========================================================================
    
    def cleanup(self) -> Dict[str, int]:
        """Run cleanup operations. Returns counts of items cleaned."""
        results = {
            "sessions_cleaned": self.session_manager._cleanup_expired(),
            "visual_memory_cleaned": self.visual_memory._cleanup(),
            "processes_cleaned": self._cleanup_processes(),
            "pulses_cleaned": self._cleanup_stale_pulses(),
        }
        return results
    
    def _cleanup_processes(self) -> int:
        """Clean up old completed/failed processes."""
        cutoff = time.time() - 3600  # 1 hour
        removed = 0
        
        with self._process_lock:
            to_remove = []
            for pid, process in self._active_processes.items():
                if process["status"] != "running":
                    completed_at = process.get("completed_at") or process.get("failed_at", 0)
                    if completed_at < cutoff:
                        to_remove.append(pid)
            
            for pid in to_remove:
                del self._active_processes[pid]
                removed += 1
        
        return removed
    
    def _cleanup_stale_pulses(self) -> int:
        """Remove very old pulses (older than 48 hours)."""
        cutoff = time.time() - 48 * 3600
        removed = 0
        
        with self._pulse_lock:
            to_remove = [
                cid for cid, pulse in self._cluster_pulses.items()
                if pulse.generated_at < cutoff
            ]
            for cid in to_remove:
                del self._cluster_pulses[cid]
                removed += 1
        
        return removed


# Singleton accessor
_global_state: Optional[GlobalState] = None


def get_global_state() -> GlobalState:
    """Get the global state singleton."""
    global _global_state
    if _global_state is None:
        _global_state = GlobalState()
    return _global_state
