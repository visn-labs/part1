"""
Session state management for user interactions.

Tracks user location, active cluster, selected camera, conversation history,
and short-term visual memory across a session.
"""
from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Set
from enum import Enum


class SessionStatus(str, Enum):
    """Session status enumeration."""
    ACTIVE = "active"
    IDLE = "idle"
    EXPIRED = "expired"


@dataclass
class SessionState:
    """
    Represents the state of a single user session.
    
    Tracks:
    - Current user location (cluster/camera context)
    - Active cluster being analyzed
    - Selected camera for focused analysis
    - Conversation history for context continuity
    - Short-term visual memory (recent reasoning outputs)
    """
    
    session_id: str
    """Unique session identifier."""
    
    user_id: Optional[str] = None
    """Associated user ID if authenticated."""
    
    # Location Context
    current_cluster_id: Optional[str] = None
    """Currently active cluster (state) being viewed."""
    
    current_camera_id: Optional[str] = None
    """Currently selected camera (land) for analysis."""
    
    current_video_id: Optional[str] = None
    """Currently loaded video ID."""
    
    # Access Control
    accessible_clusters: List[str] = field(default_factory=list)
    """List of cluster IDs the user can access."""
    
    accessible_cameras: Dict[str, List[str]] = field(default_factory=dict)
    """Mapping of cluster_id -> list of accessible camera_ids."""
    
    # Conversation State
    conversation_history: List[Dict[str, Any]] = field(default_factory=list)
    """List of conversation turns with timestamps."""
    
    # Visual Memory
    recent_reasoning_outputs: List[Dict[str, Any]] = field(default_factory=list)
    """Recent visual reasoning outputs for context."""
    
    recent_summaries: List[Dict[str, Any]] = field(default_factory=list)
    """Recent video summaries generated."""
    
    # Tracking State
    tracked_entities: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    """Entities being tracked across cameras (e.g., vehicles, people)."""
    
    # Session Metadata
    created_at: float = field(default_factory=time.time)
    """Session creation timestamp."""
    
    last_activity: float = field(default_factory=time.time)
    """Last activity timestamp."""
    
    status: SessionStatus = SessionStatus.ACTIVE
    """Current session status."""
    
    # Configuration
    preferred_grid_size: int = 3
    """User's preferred grid size for analysis."""
    
    intricacy_preference: str = "auto"
    """Preferred intricacy level: 'low', 'high', or 'auto'."""
    
    # Physical Location (standardized format)
    location_data: Optional[Dict[str, Any]] = None
    """Standardized physical location data from 3-tier detection."""
    
    def __post_init__(self):
        if not self.session_id:
            self.session_id = str(uuid.uuid4())
    
    @property
    def age_seconds(self) -> float:
        """Session age in seconds."""
        return time.time() - self.created_at
    
    @property
    def idle_seconds(self) -> float:
        """Seconds since last activity."""
        return time.time() - self.last_activity
    
    def touch(self) -> None:
        """Update last activity timestamp."""
        self.last_activity = time.time()
        if self.status == SessionStatus.IDLE:
            self.status = SessionStatus.ACTIVE
    
    def set_location(
        self,
        cluster_id: Optional[str] = None,
        camera_id: Optional[str] = None,
        video_id: Optional[str] = None,
    ) -> None:
        """Update current location context."""
        if cluster_id is not None:
            self.current_cluster_id = cluster_id
        if camera_id is not None:
            self.current_camera_id = camera_id
        if video_id is not None:
            self.current_video_id = video_id
        self.touch()
    
    def add_conversation_turn(
        self,
        role: str,
        content: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Add a conversation turn to history."""
        turn = {
            "role": role,
            "content": content,
            "timestamp": time.time(),
            "cluster_id": self.current_cluster_id,
            "camera_id": self.current_camera_id,
            "metadata": metadata or {},
        }
        self.conversation_history.append(turn)
        
        # Keep last 50 turns
        if len(self.conversation_history) > 50:
            self.conversation_history = self.conversation_history[-50:]
        
        self.touch()
    
    def add_reasoning_output(
        self,
        question: str,
        answer: str,
        video_id: str,
        confidence: float = 1.0,
        evidence: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Store a reasoning output in short-term memory."""
        output = {
            "question": question,
            "answer": answer,
            "video_id": video_id,
            "cluster_id": self.current_cluster_id,
            "camera_id": self.current_camera_id,
            "confidence": confidence,
            "evidence": evidence or {},
            "timestamp": time.time(),
        }
        self.recent_reasoning_outputs.append(output)
        
        # Keep last 20 reasoning outputs
        if len(self.recent_reasoning_outputs) > 20:
            self.recent_reasoning_outputs = self.recent_reasoning_outputs[-20:]
        
        self.touch()
    
    def add_summary(
        self,
        video_id: str,
        summary: str,
        time_range: Dict[str, float],
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Store a video summary."""
        entry = {
            "video_id": video_id,
            "summary": summary,
            "time_range": time_range,
            "cluster_id": self.current_cluster_id,
            "camera_id": self.current_camera_id,
            "metadata": metadata or {},
            "timestamp": time.time(),
        }
        self.recent_summaries.append(entry)
        
        # Keep last 30 summaries
        if len(self.recent_summaries) > 30:
            self.recent_summaries = self.recent_summaries[-30:]
        
        self.touch()
    
    def track_entity(
        self,
        entity_id: str,
        entity_type: str,
        description: str,
        first_seen: Dict[str, Any],
    ) -> None:
        """Start tracking an entity across cameras."""
        self.tracked_entities[entity_id] = {
            "type": entity_type,
            "description": description,
            "first_seen": first_seen,
            "sightings": [first_seen],
            "last_updated": time.time(),
        }
        self.touch()
    
    def update_entity_tracking(
        self,
        entity_id: str,
        sighting: Dict[str, Any],
    ) -> None:
        """Add a new sighting for a tracked entity."""
        if entity_id in self.tracked_entities:
            self.tracked_entities[entity_id]["sightings"].append(sighting)
            self.tracked_entities[entity_id]["last_updated"] = time.time()
            self.touch()
    
    def get_recent_context(self, max_items: int = 5) -> Dict[str, Any]:
        """Get recent context for prompt injection."""
        return {
            "location": {
                "cluster_id": self.current_cluster_id,
                "camera_id": self.current_camera_id,
                "video_id": self.current_video_id,
            },
            "recent_conversations": self.conversation_history[-max_items:],
            "recent_reasoning": self.recent_reasoning_outputs[-max_items:],
            "recent_summaries": self.recent_summaries[-max_items:],
            "tracked_entities": list(self.tracked_entities.values())[:max_items],
        }
    
    def to_dict(self) -> Dict[str, Any]:
        """Serialize session state to dictionary."""
        return {
            "session_id": self.session_id,
            "user_id": self.user_id,
            "current_cluster_id": self.current_cluster_id,
            "current_camera_id": self.current_camera_id,
            "current_video_id": self.current_video_id,
            "accessible_clusters": self.accessible_clusters,
            "accessible_cameras": self.accessible_cameras,
            "conversation_count": len(self.conversation_history),
            "reasoning_count": len(self.recent_reasoning_outputs),
            "tracked_entities_count": len(self.tracked_entities),
            "created_at": self.created_at,
            "last_activity": self.last_activity,
            "status": self.status.value,
            "age_seconds": self.age_seconds,
            "idle_seconds": self.idle_seconds,
        }


class SessionManager:
    """
    Manages multiple user sessions with automatic cleanup.
    """
    
    def __init__(
        self,
        session_timeout: int = 3600,  # 1 hour
        idle_timeout: int = 900,       # 15 minutes
        max_sessions: int = 1000,
    ):
        """
        Initialize session manager.
        
        Args:
            session_timeout: Max session age in seconds.
            idle_timeout: Max idle time before session marked idle.
            max_sessions: Maximum concurrent sessions.
        """
        self.session_timeout = session_timeout
        self.idle_timeout = idle_timeout
        self.max_sessions = max_sessions
        
        self._sessions: Dict[str, SessionState] = {}
        self._user_sessions: Dict[str, str] = {}  # user_id -> session_id
    
    def create_session(
        self,
        user_id: Optional[str] = None,
        accessible_clusters: Optional[List[str]] = None,
        accessible_cameras: Optional[Dict[str, List[str]]] = None,
    ) -> SessionState:
        """Create a new session."""
        # Cleanup old sessions if at limit
        if len(self._sessions) >= self.max_sessions:
            self._cleanup_expired()
        
        session = SessionState(
            session_id=str(uuid.uuid4()),
            user_id=user_id,
            accessible_clusters=accessible_clusters or [],
            accessible_cameras=accessible_cameras or {},
        )
        
        self._sessions[session.session_id] = session
        
        if user_id:
            # End any existing session for this user
            if user_id in self._user_sessions:
                old_session_id = self._user_sessions[user_id]
                if old_session_id in self._sessions:
                    self._sessions[old_session_id].status = SessionStatus.EXPIRED
            self._user_sessions[user_id] = session.session_id
        
        return session
    
    def get_session(self, session_id: str) -> Optional[SessionState]:
        """Get session by ID."""
        session = self._sessions.get(session_id)
        if session:
            if session.age_seconds > self.session_timeout:
                session.status = SessionStatus.EXPIRED
            elif session.idle_seconds > self.idle_timeout:
                session.status = SessionStatus.IDLE
        return session
    
    def get_user_session(self, user_id: str) -> Optional[SessionState]:
        """Get active session for a user."""
        session_id = self._user_sessions.get(user_id)
        if session_id:
            return self.get_session(session_id)
        return None
    
    def end_session(self, session_id: str) -> bool:
        """End a session."""
        if session_id in self._sessions:
            session = self._sessions[session_id]
            session.status = SessionStatus.EXPIRED
            
            if session.user_id and self._user_sessions.get(session.user_id) == session_id:
                del self._user_sessions[session.user_id]
            
            return True
        return False
    
    def _cleanup_expired(self) -> int:
        """Remove expired sessions. Returns count removed."""
        now = time.time()
        expired = []
        
        for session_id, session in self._sessions.items():
            if (session.status == SessionStatus.EXPIRED or
                session.age_seconds > self.session_timeout):
                expired.append(session_id)
        
        for session_id in expired:
            session = self._sessions.pop(session_id, None)
            if session and session.user_id:
                if self._user_sessions.get(session.user_id) == session_id:
                    del self._user_sessions[session.user_id]
        
        return len(expired)
    
    @property
    def active_session_count(self) -> int:
        """Count of active sessions."""
        return sum(1 for s in self._sessions.values() 
                   if s.status == SessionStatus.ACTIVE)
    
    def get_stats(self) -> Dict[str, Any]:
        """Get session manager statistics."""
        return {
            "total_sessions": len(self._sessions),
            "active_sessions": self.active_session_count,
            "user_sessions": len(self._user_sessions),
            "max_sessions": self.max_sessions,
        }


# Global session manager instance
_session_manager: Optional[SessionManager] = None


def get_session_manager() -> SessionManager:
    """Get the global session manager instance."""
    global _session_manager
    if _session_manager is None:
        _session_manager = SessionManager()
    return _session_manager
