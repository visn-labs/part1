"""
Cartographer Agent - Living map updater based on observations.

The Cartographer Agent:
1. Learns camera relationships from tracking observations
2. Updates travel time edges in the Living Map
3. Discovers new camera connections
4. Maintains edge confidence through decay
5. Records movement patterns for future queries
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple

from ..config import get_settings
from ..state.global_state import get_global_state
from ..living_map.topology import LivingMap, CameraEdge


@dataclass
class MovementObservation:
    """
    An observed movement between cameras.
    """
    
    source_camera: str
    """Camera where entity departed from."""
    
    target_camera: str
    """Camera where entity arrived."""
    
    cluster_id: str
    """Cluster containing both cameras."""
    
    departure_time: datetime
    """Time entity left source camera view."""
    
    arrival_time: datetime
    """Time entity appeared in target camera."""
    
    entity_description: str = ""
    """Description of the moving entity."""
    
    confidence: float = 0.8
    """Confidence in this observation."""
    
    observed_travel_time: float = 0.0
    """Calculated travel time (seconds)."""
    
    movement_type: str = "walking"
    """Type of movement: walking, running, vehicle, etc."""
    
    def __post_init__(self):
        """Calculate travel time from timestamps."""
        if self.observed_travel_time == 0.0:
            self.observed_travel_time = (
                self.arrival_time - self.departure_time
            ).total_seconds()
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "source_camera": self.source_camera,
            "target_camera": self.target_camera,
            "cluster_id": self.cluster_id,
            "departure_time": self.departure_time.isoformat(),
            "arrival_time": self.arrival_time.isoformat(),
            "entity_description": self.entity_description,
            "confidence": self.confidence,
            "observed_travel_time": self.observed_travel_time,
            "movement_type": self.movement_type,
        }


class CartographerAgent:
    """
    Agent responsible for learning and updating the Living Map.
    
    Uses tracking observations to:
    - Learn travel times between cameras
    - Discover camera adjacency
    - Update edge confidences
    - Build movement pattern knowledge
    """
    
    # Minimum observations required to create a new edge
    MIN_OBSERVATIONS_FOR_NEW_EDGE = 3
    
    # Maximum plausible travel time (5 minutes)
    MAX_PLAUSIBLE_TRAVEL_TIME = 300.0
    
    # Movement type travel time multipliers
    MOVEMENT_MULTIPLIERS = {
        "walking": 1.0,
        "running": 0.5,
        "vehicle": 0.2,
        "unknown": 1.0,
    }
    
    def __init__(self):
        """Initialize the Cartographer Agent."""
        self.settings = get_settings()
        self.global_state = get_global_state()
        self.living_map = LivingMap()
        
        # Pending observations (not yet committed to map)
        self.pending_observations: Dict[str, List[MovementObservation]] = {}
        
        # Statistics
        self.stats = {
            "observations_processed": 0,
            "edges_created": 0,
            "edges_updated": 0,
            "observations_rejected": 0,
        }
    
    def record_observation(
        self,
        observation: MovementObservation,
    ) -> Dict[str, Any]:
        """
        Record a movement observation.
        
        Args:
            observation: The movement observation.
            
        Returns:
            Recording result.
        """
        # Validate observation
        validation = self._validate_observation(observation)
        if not validation["valid"]:
            self.stats["observations_rejected"] += 1
            return {
                "recorded": False,
                "reason": validation["reason"],
            }
        
        # Normalize travel time based on movement type
        normalized_time = self._normalize_travel_time(observation)
        
        # Check if edge exists
        edge_key = f"{observation.cluster_id}:{observation.source_camera}:{observation.target_camera}"
        
        topology = self.living_map.get_cluster_topology(observation.cluster_id)
        if topology:
            existing_edge = topology.get_edge(
                observation.source_camera,
                observation.target_camera,
            )
            
            if existing_edge:
                # Update existing edge
                result = self._update_edge(observation, normalized_time, topology)
                self.stats["edges_updated"] += 1
                return result
        
        # No existing edge - add to pending
        if edge_key not in self.pending_observations:
            self.pending_observations[edge_key] = []
        
        self.pending_observations[edge_key].append(observation)
        self.stats["observations_processed"] += 1
        
        # Check if enough observations to create new edge
        if len(self.pending_observations[edge_key]) >= self.MIN_OBSERVATIONS_FOR_NEW_EDGE:
            result = self._create_new_edge(edge_key)
            if result["created"]:
                self.stats["edges_created"] += 1
                del self.pending_observations[edge_key]
            return result
        
        return {
            "recorded": True,
            "pending": True,
            "observations_needed": (
                self.MIN_OBSERVATIONS_FOR_NEW_EDGE - 
                len(self.pending_observations[edge_key])
            ),
        }
    
    def _validate_observation(
        self,
        observation: MovementObservation,
    ) -> Dict[str, Any]:
        """Validate an observation for plausibility."""
        # Check travel time is positive
        if observation.observed_travel_time <= 0:
            return {
                "valid": False,
                "reason": "Travel time must be positive",
            }
        
        # Check travel time is plausible
        if observation.observed_travel_time > self.MAX_PLAUSIBLE_TRAVEL_TIME:
            return {
                "valid": False,
                "reason": f"Travel time {observation.observed_travel_time}s exceeds maximum {self.MAX_PLAUSIBLE_TRAVEL_TIME}s",
            }
        
        # Check cameras are different
        if observation.source_camera == observation.target_camera:
            return {
                "valid": False,
                "reason": "Source and target cameras must be different",
            }
        
        # Check confidence
        if observation.confidence < 0.3:
            return {
                "valid": False,
                "reason": f"Confidence {observation.confidence} too low (minimum 0.3)",
            }
        
        return {"valid": True}
    
    def _normalize_travel_time(
        self,
        observation: MovementObservation,
    ) -> float:
        """Normalize travel time to walking baseline."""
        multiplier = self.MOVEMENT_MULTIPLIERS.get(
            observation.movement_type,
            1.0,
        )
        
        # Convert to walking-equivalent time
        # (e.g., 10s by vehicle = 50s walking equivalent)
        return observation.observed_travel_time / multiplier
    
    def _update_edge(
        self,
        observation: MovementObservation,
        normalized_time: float,
        topology,
    ) -> Dict[str, Any]:
        """Update an existing edge with new observation."""
        # Update the edge
        topology.update_travel_time(
            source_id=observation.source_camera,
            target_id=observation.target_camera,
            observed_time=normalized_time,
            confidence_boost=observation.confidence * 0.1,
        )
        
        # Get updated edge info
        edge = topology.get_edge(
            observation.source_camera,
            observation.target_camera,
        )
        
        return {
            "recorded": True,
            "action": "updated",
            "edge": {
                "source": observation.source_camera,
                "target": observation.target_camera,
                "new_travel_time": edge.travel_time if edge else None,
                "confidence": edge.confidence if edge else None,
                "observations": edge.observation_count if edge else None,
            },
        }
    
    def _create_new_edge(
        self,
        edge_key: str,
    ) -> Dict[str, Any]:
        """Create a new edge from pending observations."""
        observations = self.pending_observations.get(edge_key, [])
        if len(observations) < self.MIN_OBSERVATIONS_FOR_NEW_EDGE:
            return {
                "created": False,
                "reason": "Insufficient observations",
            }
        
        # Parse edge key
        parts = edge_key.split(":")
        cluster_id, source_camera, target_camera = parts[0], parts[1], parts[2]
        
        # Calculate average travel time
        total_time = 0.0
        total_weight = 0.0
        
        for obs in observations:
            normalized = self._normalize_travel_time(obs)
            weight = obs.confidence
            total_time += normalized * weight
            total_weight += weight
        
        avg_travel_time = total_time / total_weight if total_weight > 0 else 30.0
        
        # Calculate initial confidence based on observation consistency
        times = [self._normalize_travel_time(obs) for obs in observations]
        variance = sum((t - avg_travel_time) ** 2 for t in times) / len(times)
        # Lower variance = higher confidence
        consistency_score = max(0.3, 1.0 - (variance / 100))
        
        # Get or create topology
        topology = self.living_map.get_cluster_topology(cluster_id)
        if not topology:
            # Register the cluster first
            self.living_map.register_cluster_topology(cluster_id)
            topology = self.living_map.get_cluster_topology(cluster_id)
        
        # Ensure cameras are registered
        if not topology.has_camera(source_camera):
            topology.add_camera_node(source_camera)
        if not topology.has_camera(target_camera):
            topology.add_camera_node(target_camera)
        
        # Create the edge
        success = topology.add_edge(
            source_id=source_camera,
            target_id=target_camera,
            travel_time=avg_travel_time,
            confidence=consistency_score,
            bidirectional=True,  # Assume bidirectional by default
        )
        
        if success:
            return {
                "created": True,
                "edge": {
                    "source": source_camera,
                    "target": target_camera,
                    "cluster": cluster_id,
                    "travel_time": avg_travel_time,
                    "confidence": consistency_score,
                    "observations": len(observations),
                },
            }
        
        return {
            "created": False,
            "reason": "Failed to add edge to topology",
        }
    
    def process_tracking_chain(
        self,
        sightings: List[Dict[str, Any]],
        cluster_id: str,
        entity_description: str,
    ) -> List[Dict[str, Any]]:
        """
        Process a chain of tracking sightings into observations.
        
        Args:
            sightings: List of {camera_id, timestamp} dicts in order.
            cluster_id: Cluster containing the cameras.
            entity_description: Description of tracked entity.
            
        Returns:
            List of recording results.
        """
        if len(sightings) < 2:
            return []
        
        results = []
        
        for i in range(len(sightings) - 1):
            current = sightings[i]
            next_sight = sightings[i + 1]
            
            # Parse timestamps
            if isinstance(current["timestamp"], str):
                departure = datetime.fromisoformat(current["timestamp"])
            else:
                departure = current["timestamp"]
            
            if isinstance(next_sight["timestamp"], str):
                arrival = datetime.fromisoformat(next_sight["timestamp"])
            else:
                arrival = next_sight["timestamp"]
            
            # Create observation
            observation = MovementObservation(
                source_camera=current["camera_id"],
                target_camera=next_sight["camera_id"],
                cluster_id=cluster_id,
                departure_time=departure,
                arrival_time=arrival,
                entity_description=entity_description,
                confidence=current.get("confidence", 0.7),
            )
            
            result = self.record_observation(observation)
            result["sighting_index"] = i
            results.append(result)
        
        return results
    
    def decay_stale_edges(
        self,
        cluster_id: Optional[str] = None,
        max_age_hours: float = 24.0,
    ) -> Dict[str, Any]:
        """
        Apply decay to edges that haven't been observed recently.
        
        Args:
            cluster_id: Specific cluster to decay (None for all).
            max_age_hours: Age threshold for decay.
            
        Returns:
            Decay results.
        """
        decayed = []
        
        clusters = [cluster_id] if cluster_id else list(self.living_map._topologies.keys())
        
        for cid in clusters:
            topology = self.living_map.get_cluster_topology(cid)
            if topology:
                for edge in topology.get_all_edges():
                    age_hours = (datetime.now() - edge.last_updated).total_seconds() / 3600
                    
                    if age_hours > max_age_hours:
                        # Apply decay
                        decay_factor = 0.95 ** (age_hours / max_age_hours)
                        old_confidence = edge.confidence
                        edge.decay_confidence(decay_factor)
                        
                        decayed.append({
                            "cluster": cid,
                            "source": edge.source_id,
                            "target": edge.target_id,
                            "old_confidence": old_confidence,
                            "new_confidence": edge.confidence,
                        })
        
        return {
            "edges_decayed": len(decayed),
            "details": decayed,
        }
    
    def get_map_statistics(
        self,
        cluster_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Get statistics about the living map.
        
        Args:
            cluster_id: Specific cluster (None for all).
            
        Returns:
            Statistics dict.
        """
        stats = {
            "agent_stats": self.stats.copy(),
            "pending_observations": {
                k: len(v) for k, v in self.pending_observations.items()
            },
            "clusters": {},
        }
        
        clusters = [cluster_id] if cluster_id else list(self.living_map._topologies.keys())
        
        for cid in clusters:
            topology = self.living_map.get_cluster_topology(cid)
            if topology:
                edges = topology.get_all_edges()
                stats["clusters"][cid] = {
                    "camera_count": len(topology._adjacency),
                    "edge_count": len(edges),
                    "avg_travel_time": (
                        sum(e.travel_time for e in edges) / len(edges)
                        if edges else 0
                    ),
                    "avg_confidence": (
                        sum(e.confidence for e in edges) / len(edges)
                        if edges else 0
                    ),
                }
        
        return stats
    
    def export_map_data(
        self,
        cluster_id: str,
    ) -> Dict[str, Any]:
        """
        Export map data for a cluster.
        
        Args:
            cluster_id: Cluster to export.
            
        Returns:
            Exportable map data.
        """
        topology = self.living_map.get_cluster_topology(cluster_id)
        if not topology:
            return {"error": f"Cluster {cluster_id} not found"}
        
        cameras = []
        for camera_id in topology._adjacency.keys():
            node = topology.get_camera(camera_id)
            if node:
                cameras.append({
                    "id": node.camera_id,
                    "name": node.camera_name,
                    "type": node.camera_type,
                    "location": node.location.to_dict() if node.location else None,
                })
        
        edges = []
        for edge in topology.get_all_edges():
            edges.append({
                "source": edge.source_id,
                "target": edge.target_id,
                "travel_time": edge.travel_time,
                "confidence": edge.confidence,
                "observations": edge.observation_count,
                "last_updated": edge.last_updated.isoformat(),
            })
        
        return {
            "cluster_id": cluster_id,
            "cameras": cameras,
            "edges": edges,
            "exported_at": datetime.now().isoformat(),
        }
