"""
Cluster topology graph structures.

Implements the graph-based representation of camera networks
with nodes, edges, and travel time calculations.
"""
from __future__ import annotations

import time
import math
import json
import threading
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple
from enum import Enum
from pathlib import Path


class CameraStatus(str, Enum):
    """Camera operational status."""
    ACTIVE = "active"
    INACTIVE = "inactive"
    MAINTENANCE = "maintenance"
    OFFLINE = "offline"


class CameraType(str, Enum):
    """Camera type classification."""
    FIXED = "fixed"
    PTZ = "ptz"  # Pan-Tilt-Zoom
    DOME = "dome"
    MOBILE = "mobile"
    ENTRANCE = "entrance"
    EXIT = "exit"
    OVERVIEW = "overview"


@dataclass
class GeoLocation:
    """Geographic location data."""
    
    latitude: float = 0.0
    longitude: float = 0.0
    altitude: float = 0.0
    floor: Optional[int] = None
    zone: Optional[str] = None
    
    def distance_to(self, other: 'GeoLocation') -> float:
        """Calculate distance to another location in meters (Haversine)."""
        if not (self.latitude and self.longitude and other.latitude and other.longitude):
            return 0.0
        
        R = 6371000  # Earth radius in meters
        
        lat1 = math.radians(self.latitude)
        lat2 = math.radians(other.latitude)
        delta_lat = math.radians(other.latitude - self.latitude)
        delta_lon = math.radians(other.longitude - self.longitude)
        
        a = (math.sin(delta_lat / 2) ** 2 +
             math.cos(lat1) * math.cos(lat2) * math.sin(delta_lon / 2) ** 2)
        c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))
        
        return R * c
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "latitude": self.latitude,
            "longitude": self.longitude,
            "altitude": self.altitude,
            "floor": self.floor,
            "zone": self.zone,
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'GeoLocation':
        return cls(
            latitude=data.get("latitude", 0.0),
            longitude=data.get("longitude", 0.0),
            altitude=data.get("altitude", 0.0),
            floor=data.get("floor"),
            zone=data.get("zone"),
        )


@dataclass
class CameraNode:
    """
    Represents a camera in the topology graph.
    
    Attributes:
        camera_id: Unique camera identifier
        cluster_id: Parent cluster ID
        name: Human-readable camera name
        location: Geographic location
        camera_type: Type of camera
        status: Operational status
        field_of_view: FOV in degrees
        coverage_zones: Zones this camera covers
        metadata: Additional metadata
    """
    
    camera_id: str
    """Unique camera identifier."""
    
    cluster_id: str
    """Parent cluster this camera belongs to."""
    
    name: str
    """Human-readable camera name."""
    
    location: GeoLocation = field(default_factory=GeoLocation)
    """Physical location of the camera."""
    
    camera_type: CameraType = CameraType.FIXED
    """Type of camera."""
    
    status: CameraStatus = CameraStatus.ACTIVE
    """Operational status."""
    
    field_of_view: float = 90.0
    """Field of view in degrees."""
    
    coverage_zones: List[str] = field(default_factory=list)
    """Named zones this camera covers."""
    
    neighboring_cameras: List[str] = field(default_factory=list)
    """IDs of directly connected cameras."""
    
    metadata: Dict[str, Any] = field(default_factory=dict)
    """Additional metadata."""
    
    created_at: float = field(default_factory=time.time)
    """Node creation timestamp."""
    
    last_seen: float = field(default_factory=time.time)
    """Last activity timestamp."""
    
    def to_dict(self) -> Dict[str, Any]:
        """Serialize to dictionary."""
        return {
            "camera_id": self.camera_id,
            "cluster_id": self.cluster_id,
            "name": self.name,
            "location": self.location.to_dict(),
            "camera_type": self.camera_type.value,
            "status": self.status.value,
            "field_of_view": self.field_of_view,
            "coverage_zones": self.coverage_zones,
            "neighboring_cameras": self.neighboring_cameras,
            "metadata": self.metadata,
            "created_at": self.created_at,
            "last_seen": self.last_seen,
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'CameraNode':
        """Deserialize from dictionary."""
        return cls(
            camera_id=data["camera_id"],
            cluster_id=data["cluster_id"],
            name=data["name"],
            location=GeoLocation.from_dict(data.get("location", {})),
            camera_type=CameraType(data.get("camera_type", "fixed")),
            status=CameraStatus(data.get("status", "active")),
            field_of_view=data.get("field_of_view", 90.0),
            coverage_zones=data.get("coverage_zones", []),
            neighboring_cameras=data.get("neighboring_cameras", []),
            metadata=data.get("metadata", {}),
            created_at=data.get("created_at", time.time()),
            last_seen=data.get("last_seen", time.time()),
        )


@dataclass
class CameraEdge:
    """
    Represents a connection between two cameras.
    
    Weighted by travel time (how long it takes an object to move
    from one camera's view to another).
    """
    
    source_camera_id: str
    """Source camera ID."""
    
    target_camera_id: str
    """Target camera ID."""
    
    travel_time_seconds: float
    """Expected travel time in seconds."""
    
    travel_time_std: float = 0.0
    """Standard deviation of travel time."""
    
    observation_count: int = 0
    """Number of observations used to calculate this edge."""
    
    last_observation: float = field(default_factory=time.time)
    """Timestamp of last observation."""
    
    confidence: float = 0.5
    """Confidence in this edge (0-1)."""
    
    bidirectional: bool = True
    """Whether travel is possible both ways."""
    
    path_type: str = "direct"
    """Type: 'direct', 'corridor', 'outdoor', 'elevator', etc."""
    
    metadata: Dict[str, Any] = field(default_factory=dict)
    """Additional metadata."""
    
    @property
    def edge_id(self) -> str:
        """Unique edge identifier."""
        return f"{self.source_camera_id}->{self.target_camera_id}"
    
    @property
    def age_hours(self) -> float:
        """Age of last observation in hours."""
        return (time.time() - self.last_observation) / 3600
    
    def update_travel_time(
        self,
        observed_time: float,
        decay_factor: float = 0.9,
    ) -> None:
        """
        Update travel time with new observation using exponential moving average.
        
        Args:
            observed_time: Newly observed travel time in seconds.
            decay_factor: Weight for historical data (0-1).
        """
        if self.observation_count == 0:
            self.travel_time_seconds = observed_time
            self.travel_time_std = 0.0
        else:
            # Exponential moving average
            old_mean = self.travel_time_seconds
            self.travel_time_seconds = (
                decay_factor * self.travel_time_seconds +
                (1 - decay_factor) * observed_time
            )
            
            # Update standard deviation estimate
            variance = (observed_time - old_mean) ** 2
            self.travel_time_std = math.sqrt(
                decay_factor * (self.travel_time_std ** 2) +
                (1 - decay_factor) * variance
            )
        
        self.observation_count += 1
        self.last_observation = time.time()
        
        # Increase confidence with more observations
        self.confidence = min(1.0, 0.3 + 0.7 * (1 - math.exp(-self.observation_count / 10)))
    
    def decay_confidence(self, hours_passed: float, decay_rate: float = 0.01) -> None:
        """Gradually lower confidence over time."""
        self.confidence = max(0.1, self.confidence * math.exp(-decay_rate * hours_passed))
    
    def to_dict(self) -> Dict[str, Any]:
        """Serialize to dictionary."""
        return {
            "source_camera_id": self.source_camera_id,
            "target_camera_id": self.target_camera_id,
            "travel_time_seconds": self.travel_time_seconds,
            "travel_time_std": self.travel_time_std,
            "observation_count": self.observation_count,
            "last_observation": self.last_observation,
            "confidence": self.confidence,
            "bidirectional": self.bidirectional,
            "path_type": self.path_type,
            "metadata": self.metadata,
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'CameraEdge':
        """Deserialize from dictionary."""
        return cls(
            source_camera_id=data["source_camera_id"],
            target_camera_id=data["target_camera_id"],
            travel_time_seconds=data["travel_time_seconds"],
            travel_time_std=data.get("travel_time_std", 0.0),
            observation_count=data.get("observation_count", 0),
            last_observation=data.get("last_observation", time.time()),
            confidence=data.get("confidence", 0.5),
            bidirectional=data.get("bidirectional", True),
            path_type=data.get("path_type", "direct"),
            metadata=data.get("metadata", {}),
        )


class ClusterTopology:
    """
    Graph representation of cameras within a single cluster.
    
    Provides methods for:
    - Adding/removing cameras and connections
    - Finding neighbors within travel time
    - Path finding between cameras
    - Topology serialization
    """
    
    def __init__(self, cluster_id: str, name: str = ""):
        """
        Initialize cluster topology.
        
        Args:
            cluster_id: Unique cluster identifier.
            name: Human-readable cluster name.
        """
        self.cluster_id = cluster_id
        self.name = name or cluster_id
        
        self._nodes: Dict[str, CameraNode] = {}
        self._edges: Dict[str, CameraEdge] = {}  # edge_id -> edge
        self._adjacency: Dict[str, Set[str]] = {}  # camera_id -> set of neighbor ids
        
        self._lock = threading.RLock()
        self.created_at = time.time()
        self.last_modified = time.time()
    
    def add_camera(self, camera: CameraNode) -> None:
        """Add a camera to the topology."""
        with self._lock:
            self._nodes[camera.camera_id] = camera
            if camera.camera_id not in self._adjacency:
                self._adjacency[camera.camera_id] = set()
            self.last_modified = time.time()
    
    def remove_camera(self, camera_id: str) -> bool:
        """Remove a camera and all its edges."""
        with self._lock:
            if camera_id not in self._nodes:
                return False
            
            # Remove all edges involving this camera
            edges_to_remove = [
                eid for eid, edge in self._edges.items()
                if edge.source_camera_id == camera_id or edge.target_camera_id == camera_id
            ]
            for eid in edges_to_remove:
                self._remove_edge_by_id(eid)
            
            # Remove from adjacency
            del self._adjacency[camera_id]
            for neighbors in self._adjacency.values():
                neighbors.discard(camera_id)
            
            # Remove node
            del self._nodes[camera_id]
            self.last_modified = time.time()
            return True
    
    def get_camera(self, camera_id: str) -> Optional[CameraNode]:
        """Get a camera by ID."""
        return self._nodes.get(camera_id)
    
    def list_cameras(self) -> List[CameraNode]:
        """List all cameras in the cluster."""
        return list(self._nodes.values())
    
    def add_edge(
        self,
        source_id: str,
        target_id: str,
        travel_time: float,
        bidirectional: bool = True,
        path_type: str = "direct",
    ) -> CameraEdge:
        """
        Add or update an edge between cameras.
        
        Args:
            source_id: Source camera ID.
            target_id: Target camera ID.
            travel_time: Expected travel time in seconds.
            bidirectional: Whether edge goes both ways.
            path_type: Type of path.
            
        Returns:
            The created/updated edge.
        """
        with self._lock:
            edge_id = f"{source_id}->{target_id}"
            
            if edge_id in self._edges:
                # Update existing edge
                edge = self._edges[edge_id]
                edge.update_travel_time(travel_time)
            else:
                # Create new edge
                edge = CameraEdge(
                    source_camera_id=source_id,
                    target_camera_id=target_id,
                    travel_time_seconds=travel_time,
                    bidirectional=bidirectional,
                    path_type=path_type,
                )
                self._edges[edge_id] = edge
                
                # Update adjacency
                if source_id not in self._adjacency:
                    self._adjacency[source_id] = set()
                self._adjacency[source_id].add(target_id)
                
                if bidirectional:
                    if target_id not in self._adjacency:
                        self._adjacency[target_id] = set()
                    self._adjacency[target_id].add(source_id)
                    
                    # Create reverse edge
                    reverse_id = f"{target_id}->{source_id}"
                    if reverse_id not in self._edges:
                        reverse_edge = CameraEdge(
                            source_camera_id=target_id,
                            target_camera_id=source_id,
                            travel_time_seconds=travel_time,
                            bidirectional=True,
                            path_type=path_type,
                        )
                        self._edges[reverse_id] = reverse_edge
            
            self.last_modified = time.time()
            return edge
    
    def get_edge(self, source_id: str, target_id: str) -> Optional[CameraEdge]:
        """Get edge between two cameras."""
        edge_id = f"{source_id}->{target_id}"
        return self._edges.get(edge_id)
    
    def _remove_edge_by_id(self, edge_id: str) -> None:
        """Internal: Remove edge by ID."""
        if edge_id in self._edges:
            edge = self._edges.pop(edge_id)
            # Update adjacency
            if edge.source_camera_id in self._adjacency:
                self._adjacency[edge.source_camera_id].discard(edge.target_camera_id)
    
    def get_neighbors(self, camera_id: str) -> List[str]:
        """Get IDs of neighboring cameras."""
        return list(self._adjacency.get(camera_id, set()))
    
    def get_cameras_within_travel_time(
        self,
        camera_id: str,
        max_seconds: float,
    ) -> List[Tuple[str, float]]:
        """
        Find cameras reachable within given travel time.
        
        Args:
            camera_id: Starting camera.
            max_seconds: Maximum travel time.
            
        Returns:
            List of (camera_id, travel_time) tuples.
        """
        with self._lock:
            if camera_id not in self._nodes:
                return []
            
            # Dijkstra-like search
            visited: Set[str] = set()
            distances: Dict[str, float] = {camera_id: 0.0}
            results: List[Tuple[str, float]] = []
            
            # Priority queue simulation
            frontier = [(0.0, camera_id)]
            
            while frontier:
                # Pop minimum distance
                frontier.sort(key=lambda x: x[0])
                dist, current = frontier.pop(0)
                
                if current in visited:
                    continue
                visited.add(current)
                
                if current != camera_id:
                    results.append((current, dist))
                
                # Explore neighbors
                for neighbor_id in self._adjacency.get(current, set()):
                    if neighbor_id in visited:
                        continue
                    
                    edge = self.get_edge(current, neighbor_id)
                    if not edge:
                        continue
                    
                    new_dist = dist + edge.travel_time_seconds
                    if new_dist > max_seconds:
                        continue
                    
                    if neighbor_id not in distances or new_dist < distances[neighbor_id]:
                        distances[neighbor_id] = new_dist
                        frontier.append((new_dist, neighbor_id))
            
            return results
    
    def to_dict(self) -> Dict[str, Any]:
        """Serialize topology to dictionary."""
        return {
            "cluster_id": self.cluster_id,
            "name": self.name,
            "nodes": [node.to_dict() for node in self._nodes.values()],
            "edges": [edge.to_dict() for edge in self._edges.values()],
            "created_at": self.created_at,
            "last_modified": self.last_modified,
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'ClusterTopology':
        """Deserialize from dictionary."""
        topology = cls(
            cluster_id=data["cluster_id"],
            name=data.get("name", ""),
        )
        topology.created_at = data.get("created_at", time.time())
        topology.last_modified = data.get("last_modified", time.time())
        
        # Load nodes
        for node_data in data.get("nodes", []):
            node = CameraNode.from_dict(node_data)
            topology.add_camera(node)
        
        # Load edges
        for edge_data in data.get("edges", []):
            edge = CameraEdge.from_dict(edge_data)
            topology._edges[edge.edge_id] = edge
            
            # Rebuild adjacency
            if edge.source_camera_id not in topology._adjacency:
                topology._adjacency[edge.source_camera_id] = set()
            topology._adjacency[edge.source_camera_id].add(edge.target_camera_id)
        
        return topology


class LivingMap:
    """
    The complete "Living Map" managing all cluster topologies.
    
    Features:
    - Multi-cluster management
    - Cross-cluster path finding (future)
    - Persistence to disk
    - Auto-learning from observations
    """
    
    _instance: Optional['LivingMap'] = None
    _lock = threading.Lock()
    
    def __new__(cls) -> 'LivingMap':
        """Singleton pattern."""
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
                    cls._instance._initialized = False
        return cls._instance
    
    def __init__(self):
        """Initialize the living map."""
        if self._initialized:
            return
        
        self._initialized = True
        self._clusters: Dict[str, ClusterTopology] = {}
        self._cluster_lock = threading.RLock()
        self.created_at = time.time()
    
    def create_cluster(self, cluster_id: str, name: str = "") -> ClusterTopology:
        """Create a new cluster topology."""
        with self._cluster_lock:
            if cluster_id in self._clusters:
                return self._clusters[cluster_id]
            
            topology = ClusterTopology(cluster_id, name)
            self._clusters[cluster_id] = topology
            return topology
    
    def get_cluster(self, cluster_id: str) -> Optional[ClusterTopology]:
        """Get a cluster topology."""
        return self._clusters.get(cluster_id)
    
    def get_cluster_topology(self, cluster_id: str) -> Optional[ClusterTopology]:
        """Alias for get_cluster for backward compatibility."""
        return self.get_cluster(cluster_id)
    
    def ensure_cluster(self, cluster_id: str, name: str = "") -> ClusterTopology:
        """
        Get an existing cluster or create a new one if it doesn't exist.
        
        Args:
            cluster_id: Cluster identifier.
            name: Optional name for new cluster.
            
        Returns:
            ClusterTopology (existing or newly created).
        """
        existing = self.get_cluster(cluster_id)
        if existing:
            return existing
        return self.create_cluster(cluster_id, name)
    
    def list_clusters(self) -> List[str]:
        """List all cluster IDs."""
        return list(self._clusters.keys())
    
    def record_object_movement(
        self,
        source_cluster_id: str,
        source_camera_id: str,
        target_camera_id: str,
        travel_time_seconds: float,
        target_cluster_id: Optional[str] = None,
    ) -> Optional[CameraEdge]:
        """
        Record an observed object movement between cameras.
        
        This is the main learning mechanism - when the system
        successfully tracks an object, it updates the map.
        
        Args:
            source_cluster_id: Source cluster.
            source_camera_id: Source camera.
            target_camera_id: Target camera.
            travel_time_seconds: Observed travel time.
            target_cluster_id: Target cluster (defaults to source).
            
        Returns:
            Updated edge or None if clusters don't exist.
        """
        target_cluster_id = target_cluster_id or source_cluster_id
        
        # For now, only support same-cluster movements
        if source_cluster_id != target_cluster_id:
            return None  # Cross-cluster not yet implemented
        
        cluster = self.get_cluster(source_cluster_id)
        if not cluster:
            return None
        
        return cluster.add_edge(
            source_camera_id,
            target_camera_id,
            travel_time_seconds,
            bidirectional=True,
        )
    
    def get_search_cameras(
        self,
        cluster_id: str,
        camera_id: str,
        elapsed_seconds: float,
        tolerance_factor: float = 1.5,
    ) -> List[Dict[str, Any]]:
        """
        Get cameras where an object might be after elapsed time.
        
        Used by the Context Scout to determine search space.
        
        Args:
            cluster_id: Current cluster.
            camera_id: Last known camera.
            elapsed_seconds: Time since last sighting.
            tolerance_factor: Multiply travel time by this for range.
            
        Returns:
            List of candidate cameras with time windows.
        """
        cluster = self.get_cluster(cluster_id)
        if not cluster:
            return []
        
        # Get cameras within extended travel time
        max_time = elapsed_seconds * tolerance_factor
        reachable = cluster.get_cameras_within_travel_time(camera_id, max_time)
        
        results = []
        for target_id, travel_time in reachable:
            edge = cluster.get_edge(camera_id, target_id)
            
            # Calculate time window when object might appear
            earliest = travel_time - (edge.travel_time_std if edge else 0)
            latest = travel_time + (edge.travel_time_std if edge else 0) * 2
            
            results.append({
                "camera_id": target_id,
                "expected_travel_time": travel_time,
                "time_window": {
                    "earliest": max(0, elapsed_seconds - latest),
                    "latest": elapsed_seconds + (latest - earliest),
                },
                "confidence": edge.confidence if edge else 0.5,
            })
        
        return results
    
    def decay_all_edges(self, hours_since_last_decay: float = 1.0) -> int:
        """
        Decay confidence on all edges that haven't been used.
        
        Call periodically (e.g., hourly) to maintain map freshness.
        
        Returns:
            Number of edges decayed.
        """
        count = 0
        with self._cluster_lock:
            for cluster in self._clusters.values():
                for edge in cluster._edges.values():
                    if edge.age_hours > hours_since_last_decay:
                        edge.decay_confidence(hours_since_last_decay)
                        count += 1
        return count
    
    def save_to_file(self, path: str) -> None:
        """Save living map to JSON file."""
        data = {
            "created_at": self.created_at,
            "saved_at": time.time(),
            "clusters": {
                cid: cluster.to_dict()
                for cid, cluster in self._clusters.items()
            },
        }
        
        with open(path, "w") as f:
            json.dump(data, f, indent=2)
    
    def load_from_file(self, path: str) -> bool:
        """Load living map from JSON file."""
        try:
            with open(path, "r") as f:
                data = json.load(f)
            
            with self._cluster_lock:
                self._clusters.clear()
                
                for cid, cluster_data in data.get("clusters", {}).items():
                    cluster = ClusterTopology.from_dict(cluster_data)
                    self._clusters[cid] = cluster
            
            return True
        except Exception:
            return False
    
    def get_stats(self) -> Dict[str, Any]:
        """Get living map statistics."""
        total_cameras = 0
        total_edges = 0
        
        for cluster in self._clusters.values():
            total_cameras += len(cluster._nodes)
            total_edges += len(cluster._edges)
        
        return {
            "cluster_count": len(self._clusters),
            "total_cameras": total_cameras,
            "total_edges": total_edges,
            "created_at": self.created_at,
        }


# Singleton accessor
_living_map: Optional[LivingMap] = None


def get_living_map() -> LivingMap:
    """Get the living map singleton."""
    global _living_map
    if _living_map is None:
        _living_map = LivingMap()
    return _living_map
