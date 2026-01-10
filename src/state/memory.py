"""
Memory structures for visual and conversational context.

Provides:
- VisualMemory: Stores visual analysis results for cross-reference
- ConversationHistory: Maintains conversation context with compression
- ShortTermMemory: Ephemeral storage for reasoning chains
"""
from __future__ import annotations

import time
import hashlib
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Deque
from enum import Enum


class MemoryPriority(str, Enum):
    """Priority levels for memory entries."""
    CRITICAL = "critical"  # Never auto-expire
    HIGH = "high"          # Long retention
    NORMAL = "normal"      # Standard retention
    LOW = "low"            # Short retention


@dataclass
class VisualMemoryEntry:
    """Single entry in visual memory."""
    
    entry_id: str
    """Unique entry identifier."""
    
    video_id: str
    """Source video ID."""
    
    cluster_id: str
    """Cluster where observation was made."""
    
    camera_id: str
    """Camera that captured this."""
    
    timestamp_range: Dict[str, float]
    """Start and end timestamps in video."""
    
    observation_type: str
    """Type: 'summary', 'reasoning', 'detection', 'tracking'."""
    
    content: str
    """The actual observation/analysis text."""
    
    entities_mentioned: List[str] = field(default_factory=list)
    """Entity IDs mentioned in this observation."""
    
    event_tokens: List[str] = field(default_factory=list)
    """Searchable event tokens (e.g., 'red truck', 'loitering')."""
    
    confidence: float = 1.0
    """Confidence score 0-1."""
    
    priority: MemoryPriority = MemoryPriority.NORMAL
    """Retention priority."""
    
    created_at: float = field(default_factory=time.time)
    """Creation timestamp."""
    
    accessed_count: int = 0
    """Number of times this memory was accessed."""
    
    last_accessed: float = field(default_factory=time.time)
    """Last access timestamp."""
    
    metadata: Dict[str, Any] = field(default_factory=dict)
    """Additional metadata."""
    
    def touch(self) -> None:
        """Mark as accessed."""
        self.accessed_count += 1
        self.last_accessed = time.time()
    
    @property
    def age_seconds(self) -> float:
        """Age in seconds."""
        return time.time() - self.created_at
    
    def to_dict(self) -> Dict[str, Any]:
        """Serialize to dictionary."""
        return {
            "entry_id": self.entry_id,
            "video_id": self.video_id,
            "cluster_id": self.cluster_id,
            "camera_id": self.camera_id,
            "timestamp_range": self.timestamp_range,
            "observation_type": self.observation_type,
            "content": self.content,
            "entities_mentioned": self.entities_mentioned,
            "event_tokens": self.event_tokens,
            "confidence": self.confidence,
            "priority": self.priority.value,
            "created_at": self.created_at,
            "accessed_count": self.accessed_count,
        }


class VisualMemory:
    """
    Stores visual analysis results for cross-reference and context injection.
    
    Supports:
    - Temporal queries (what happened at time X)
    - Spatial queries (what happened at camera Y)
    - Entity queries (where was entity Z seen)
    - Event token search (find all 'red truck' mentions)
    """
    
    def __init__(
        self,
        max_entries: int = 500,
        retention_hours: float = 24.0,
    ):
        """
        Initialize visual memory.
        
        Args:
            max_entries: Maximum entries to keep.
            retention_hours: Default retention period.
        """
        self.max_entries = max_entries
        self.retention_hours = retention_hours
        
        self._entries: Dict[str, VisualMemoryEntry] = {}
        self._by_cluster: Dict[str, List[str]] = {}
        self._by_camera: Dict[str, List[str]] = {}
        self._by_entity: Dict[str, List[str]] = {}
        self._by_token: Dict[str, List[str]] = {}
    
    def _generate_entry_id(self, video_id: str, content: str) -> str:
        """Generate unique entry ID."""
        raw = f"{video_id}:{content}:{time.time()}"
        return hashlib.sha256(raw.encode()).hexdigest()[:16]
    
    def add_entry(
        self,
        video_id: str,
        cluster_id: str,
        camera_id: str,
        timestamp_range: Dict[str, float],
        observation_type: str,
        content: str,
        entities: Optional[List[str]] = None,
        event_tokens: Optional[List[str]] = None,
        confidence: float = 1.0,
        priority: MemoryPriority = MemoryPriority.NORMAL,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> VisualMemoryEntry:
        """Add a new visual memory entry."""
        # Cleanup if at capacity
        if len(self._entries) >= self.max_entries:
            self._cleanup()
        
        entry_id = self._generate_entry_id(video_id, content)
        
        entry = VisualMemoryEntry(
            entry_id=entry_id,
            video_id=video_id,
            cluster_id=cluster_id,
            camera_id=camera_id,
            timestamp_range=timestamp_range,
            observation_type=observation_type,
            content=content,
            entities_mentioned=entities or [],
            event_tokens=event_tokens or [],
            confidence=confidence,
            priority=priority,
            metadata=metadata or {},
        )
        
        self._entries[entry_id] = entry
        
        # Index by cluster
        if cluster_id not in self._by_cluster:
            self._by_cluster[cluster_id] = []
        self._by_cluster[cluster_id].append(entry_id)
        
        # Index by camera
        camera_key = f"{cluster_id}/{camera_id}"
        if camera_key not in self._by_camera:
            self._by_camera[camera_key] = []
        self._by_camera[camera_key].append(entry_id)
        
        # Index by entities
        for entity in (entities or []):
            if entity not in self._by_entity:
                self._by_entity[entity] = []
            self._by_entity[entity].append(entry_id)
        
        # Index by event tokens
        for token in (event_tokens or []):
            token_lower = token.lower()
            if token_lower not in self._by_token:
                self._by_token[token_lower] = []
            self._by_token[token_lower].append(entry_id)
        
        return entry
    
    def get_entry(self, entry_id: str) -> Optional[VisualMemoryEntry]:
        """Get entry by ID."""
        entry = self._entries.get(entry_id)
        if entry:
            entry.touch()
        return entry
    
    def query_by_cluster(
        self,
        cluster_id: str,
        limit: int = 20,
        observation_type: Optional[str] = None,
        start_time: Optional[str] = None,
        end_time: Optional[str] = None,
    ) -> List[VisualMemoryEntry]:
        """Query entries by cluster with optional time filtering."""
        entry_ids = self._by_cluster.get(cluster_id, [])
        entries = []
        
        for eid in reversed(entry_ids[-limit * 2:]):  # Check more than limit
            entry = self._entries.get(eid)
            if entry:
                if observation_type and entry.observation_type != observation_type:
                    continue
                # Time filtering
                if start_time and entry.timestamp < start_time:
                    continue
                if end_time and entry.timestamp > end_time:
                    continue
                entry.touch()
                entries.append(entry)
                if len(entries) >= limit:
                    break
        
        return entries
    
    def query_by_camera(
        self,
        cluster_id: str,
        camera_id: str,
        limit: int = 20,
    ) -> List[VisualMemoryEntry]:
        """Query entries by camera."""
        camera_key = f"{cluster_id}/{camera_id}"
        entry_ids = self._by_camera.get(camera_key, [])
        entries = []
        
        for eid in reversed(entry_ids[-limit:]):
            entry = self._entries.get(eid)
            if entry:
                entry.touch()
                entries.append(entry)
        
        return entries
    
    def query_by_entity(
        self,
        entity_id: str,
        limit: int = 20,
    ) -> List[VisualMemoryEntry]:
        """Query entries mentioning an entity."""
        entry_ids = self._by_entity.get(entity_id, [])
        entries = []
        
        for eid in reversed(entry_ids[-limit:]):
            entry = self._entries.get(eid)
            if entry:
                entry.touch()
                entries.append(entry)
        
        return entries
    
    def search_tokens(
        self,
        tokens: List[str],
        limit: int = 20,
        require_all: bool = False,
    ) -> List[VisualMemoryEntry]:
        """Search by event tokens."""
        if not tokens:
            return []
        
        # Get entry IDs for each token
        token_sets = []
        for token in tokens:
            token_lower = token.lower()
            entry_ids = set(self._by_token.get(token_lower, []))
            token_sets.append(entry_ids)
        
        # Combine based on require_all flag
        if require_all:
            matching_ids = set.intersection(*token_sets) if token_sets else set()
        else:
            matching_ids = set.union(*token_sets) if token_sets else set()
        
        entries = []
        for eid in matching_ids:
            entry = self._entries.get(eid)
            if entry:
                entry.touch()
                entries.append(entry)
        
        # Sort by recency and return limited results
        entries.sort(key=lambda e: e.created_at, reverse=True)
        return entries[:limit]
    
    def get_cluster_pulse(
        self,
        cluster_id: str,
        hours: float = 4.0,
    ) -> Dict[str, Any]:
        """
        Generate a 'pulse' summary for a cluster over recent hours.
        
        Returns aggregated statistics and key observations.
        """
        cutoff = time.time() - (hours * 3600)
        entries = self.query_by_cluster(cluster_id, limit=100)
        
        recent = [e for e in entries if e.created_at > cutoff]
        
        # Aggregate statistics
        all_tokens: Dict[str, int] = {}
        all_entities: Dict[str, int] = {}
        observation_types: Dict[str, int] = {}
        cameras_active: set = set()
        
        for entry in recent:
            for token in entry.event_tokens:
                all_tokens[token] = all_tokens.get(token, 0) + 1
            for entity in entry.entities_mentioned:
                all_entities[entity] = all_entities.get(entity, 0) + 1
            observation_types[entry.observation_type] = observation_types.get(entry.observation_type, 0) + 1
            cameras_active.add(entry.camera_id)
        
        # Sort by frequency
        top_tokens = sorted(all_tokens.items(), key=lambda x: x[1], reverse=True)[:10]
        top_entities = sorted(all_entities.items(), key=lambda x: x[1], reverse=True)[:10]
        
        return {
            "cluster_id": cluster_id,
            "period_hours": hours,
            "observation_count": len(recent),
            "cameras_active": list(cameras_active),
            "top_event_tokens": dict(top_tokens),
            "top_entities": dict(top_entities),
            "observation_types": observation_types,
            "generated_at": time.time(),
        }
    
    def _cleanup(self) -> int:
        """Remove old/low-priority entries. Returns count removed."""
        now = time.time()
        retention_seconds = self.retention_hours * 3600
        
        # Sort entries by priority and age
        candidates = []
        for entry in self._entries.values():
            if entry.priority == MemoryPriority.CRITICAL:
                continue
            
            age = entry.age_seconds
            score = age  # Higher = more likely to remove
            
            if entry.priority == MemoryPriority.HIGH:
                score *= 0.5
            elif entry.priority == MemoryPriority.LOW:
                score *= 2.0
            
            # Reduce score for frequently accessed entries
            if entry.accessed_count > 0:
                score /= (1 + entry.accessed_count * 0.1)
            
            candidates.append((entry.entry_id, score, age))
        
        # Sort by score (highest first = remove first)
        candidates.sort(key=lambda x: x[1], reverse=True)
        
        # Remove entries exceeding retention or capacity
        removed = 0
        target_size = int(self.max_entries * 0.8)  # Remove 20%
        
        for entry_id, score, age in candidates:
            should_remove = (
                age > retention_seconds or
                len(self._entries) - removed > target_size
            )
            
            if should_remove:
                self._remove_entry(entry_id)
                removed += 1
        
        return removed
    
    def _remove_entry(self, entry_id: str) -> None:
        """Remove entry and clean up indices."""
        entry = self._entries.pop(entry_id, None)
        if not entry:
            return
        
        # Clean up cluster index
        if entry.cluster_id in self._by_cluster:
            self._by_cluster[entry.cluster_id] = [
                eid for eid in self._by_cluster[entry.cluster_id] 
                if eid != entry_id
            ]
        
        # Clean up camera index
        camera_key = f"{entry.cluster_id}/{entry.camera_id}"
        if camera_key in self._by_camera:
            self._by_camera[camera_key] = [
                eid for eid in self._by_camera[camera_key]
                if eid != entry_id
            ]
        
        # Clean up entity indices
        for entity in entry.entities_mentioned:
            if entity in self._by_entity:
                self._by_entity[entity] = [
                    eid for eid in self._by_entity[entity]
                    if eid != entry_id
                ]
        
        # Clean up token indices
        for token in entry.event_tokens:
            token_lower = token.lower()
            if token_lower in self._by_token:
                self._by_token[token_lower] = [
                    eid for eid in self._by_token[token_lower]
                    if eid != entry_id
                ]


@dataclass
class ConversationTurn:
    """Single conversation turn."""
    
    role: str  # 'user' or 'assistant'
    content: str
    timestamp: float = field(default_factory=time.time)
    cluster_context: Optional[str] = None
    camera_context: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


class ConversationHistory:
    """
    Maintains conversation history with intelligent compression.
    
    Features:
    - Rolling window of recent turns
    - Compression of older turns to summaries
    - Context-aware retrieval
    """
    
    def __init__(
        self,
        max_recent_turns: int = 20,
        compress_after: int = 10,
    ):
        """
        Initialize conversation history.
        
        Args:
            max_recent_turns: Maximum recent turns to keep verbatim.
            compress_after: Number of turns before compression kicks in.
        """
        self.max_recent_turns = max_recent_turns
        self.compress_after = compress_after
        
        self._turns: Deque[ConversationTurn] = deque(maxlen=max_recent_turns)
        self._compressed_summaries: List[str] = []
    
    def add_turn(
        self,
        role: str,
        content: str,
        cluster_id: Optional[str] = None,
        camera_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Add a conversation turn."""
        turn = ConversationTurn(
            role=role,
            content=content,
            cluster_context=cluster_id,
            camera_context=camera_id,
            metadata=metadata or {},
        )
        self._turns.append(turn)
    
    def get_recent_turns(self, count: int = 10) -> List[ConversationTurn]:
        """Get recent conversation turns."""
        turns = list(self._turns)
        return turns[-count:] if count < len(turns) else turns
    
    def get_context_string(self, max_turns: int = 5) -> str:
        """Get conversation context as a string for prompt injection."""
        recent = self.get_recent_turns(max_turns)
        
        if not recent:
            return "No previous conversation context."
        
        lines = ["Recent conversation:"]
        for turn in recent:
            role_label = "User" if turn.role == "user" else "Assistant"
            lines.append(f"- {role_label}: {turn.content[:200]}...")
        
        return "\n".join(lines)
    
    def to_messages(self, max_turns: int = 10) -> List[Dict[str, str]]:
        """Convert to OpenAI message format."""
        recent = self.get_recent_turns(max_turns)
        return [
            {"role": t.role, "content": t.content}
            for t in recent
        ]


@dataclass
class ShortTermMemoryEntry:
    """Entry in short-term reasoning memory."""
    
    step_index: int
    reasoning_type: str
    input_summary: str
    output_summary: str
    confidence: float
    timestamp: float = field(default_factory=time.time)
    state_snapshot: Dict[str, Any] = field(default_factory=dict)


class ShortTermMemory:
    """
    Ephemeral storage for multi-step reasoning chains.
    
    Used by the Visual Reasoning Agent to maintain continuity
    across multiple grid batches.
    """
    
    def __init__(self, max_steps: int = 10):
        """Initialize short-term memory."""
        self.max_steps = max_steps
        self._steps: Deque[ShortTermMemoryEntry] = deque(maxlen=max_steps)
        self._current_chain_id: Optional[str] = None
    
    def start_chain(self, chain_id: str) -> None:
        """Start a new reasoning chain."""
        self._current_chain_id = chain_id
        self._steps.clear()
    
    def add_step(
        self,
        reasoning_type: str,
        input_summary: str,
        output_summary: str,
        confidence: float = 1.0,
        state_snapshot: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Add a reasoning step."""
        step = ShortTermMemoryEntry(
            step_index=len(self._steps),
            reasoning_type=reasoning_type,
            input_summary=input_summary,
            output_summary=output_summary,
            confidence=confidence,
            state_snapshot=state_snapshot or {},
        )
        self._steps.append(step)
    
    def get_state_summary(self) -> str:
        """Get summary of reasoning state for next step."""
        if not self._steps:
            return "No previous reasoning steps."
        
        last_step = self._steps[-1]
        
        summary_parts = [
            f"Previous step ({last_step.reasoning_type}):",
            f"- Input: {last_step.input_summary}",
            f"- Finding: {last_step.output_summary}",
            f"- Confidence: {last_step.confidence:.2f}",
        ]
        
        if len(self._steps) > 1:
            summary_parts.append(f"Total steps so far: {len(self._steps)}")
        
        return "\n".join(summary_parts)
    
    def get_accumulated_findings(self) -> List[str]:
        """Get all findings from current chain."""
        return [step.output_summary for step in self._steps]
    
    def clear(self) -> None:
        """Clear short-term memory."""
        self._steps.clear()
        self._current_chain_id = None
