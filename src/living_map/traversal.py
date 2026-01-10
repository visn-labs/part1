"""
Spatial traversal and path finding for the Living Map.

Provides:
- PathFinder: Multi-hop path finding between cameras
- SpatialQuery: Query cameras by location/zone
- NeighborResult: Structured result for neighbor queries
"""
from __future__ import annotations

import heapq
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

from .topology import ClusterTopology, CameraNode, CameraEdge, LivingMap, get_living_map


@dataclass
class NeighborResult:
    """Result from a neighbor query."""
    
    camera_id: str
    """Target camera ID."""
    
    camera_name: str
    """Camera name."""
    
    travel_time: float
    """Expected travel time in seconds."""
    
    confidence: float
    """Confidence in this route."""
    
    path: List[str] = field(default_factory=list)
    """Path of camera IDs to reach this neighbor."""
    
    time_window: Dict[str, float] = field(default_factory=dict)
    """Expected arrival time window."""
    
    def to_dict(self) -> Dict[str, Any]:
        """Serialize to dictionary."""
        return {
            "camera_id": self.camera_id,
            "camera_name": self.camera_name,
            "travel_time": self.travel_time,
            "confidence": self.confidence,
            "path": self.path,
            "time_window": self.time_window,
        }


class PathFinder:
    """
    Finds optimal paths between cameras using the living map.
    
    Uses Dijkstra's algorithm with confidence weighting.
    Can work with either a LivingMap (multi-cluster) or ClusterTopology (single cluster).
    """
    
    def __init__(self, source: Any):
        """
        Initialize path finder.
        
        Args:
            source: LivingMap or ClusterTopology to search in.
        """
        self._source = source
        self._is_living_map = hasattr(source, 'get_cluster')
    
    def _get_topology(self, cluster_id: str) -> Optional[ClusterTopology]:
        """Get topology for a cluster."""
        if self._is_living_map:
            return self._source.get_cluster(cluster_id)
        return self._source  # It's already a ClusterTopology
    
    def find_reachable_cameras(
        self,
        cluster_id: str,
        source_camera_id: str,
        max_travel_time: float = 300.0,
    ) -> List[Tuple[str, float, float]]:
        """
        Find all cameras reachable from source within travel time.
        
        Args:
            cluster_id: Cluster to search in.
            source_camera_id: Starting camera.
            max_travel_time: Maximum travel time in seconds.
            
        Returns:
            List of (camera_id, travel_time, confidence) tuples.
        """
        topology = self._get_topology(cluster_id)
        if not topology:
            return []
        
        results = self._find_all_paths_in_topology(
            topology, 
            source_camera_id,
            max_time=max_travel_time,
        )
        
        return [
            (r["camera_id"], r["total_time"], r["confidence"])
            for r in results
        ]
    
    def _find_all_paths_in_topology(
        self,
        topology: ClusterTopology,
        source_id: str,
        max_hops: int = 10,
        max_time: float = 300.0,
    ) -> List[Dict[str, Any]]:
        """Find all reachable cameras within constraints in a topology."""
        results = []
        visited = {source_id}
        
        # BFS with depth and time limits
        queue: List[Tuple[List[str], float]] = [([source_id], 0.0)]
        
        while queue:
            path, total_time = queue.pop(0)
            current = path[-1]
            
            if len(path) > max_hops + 1:
                continue
            
            for neighbor_id in topology.get_neighbors(current):
                if neighbor_id in visited:
                    continue
                
                edge = topology.get_edge(current, neighbor_id)
                if not edge:
                    continue
                
                new_time = total_time + edge.travel_time_seconds
                if new_time > max_time:
                    continue
                
                new_path = path + [neighbor_id]
                visited.add(neighbor_id)
                
                # Calculate path confidence
                confidence = 1.0
                for i in range(len(new_path) - 1):
                    e = topology.get_edge(new_path[i], new_path[i + 1])
                    if e:
                        confidence *= e.confidence
                
                results.append({
                    "camera_id": neighbor_id,
                    "path": new_path,
                    "total_time": new_time,
                    "hops": len(new_path) - 1,
                    "confidence": confidence,
                })
                
                queue.append((new_path, new_time))
        
        return results
    
    def find_path(
        self,
        cluster_id: str,
        source_id: str,
        target_id: str,
        use_confidence: bool = True,
    ) -> Optional[Dict[str, Any]]:
        """
        Find optimal path between two cameras.
        
        Args:
            cluster_id: Cluster containing the cameras.
            source_id: Source camera ID.
            target_id: Target camera ID.
            use_confidence: Weight by edge confidence.
            
        Returns:
            Path info dict or None if no path exists.
        """
        topology = self._get_topology(cluster_id)
        if not topology:
            return None
        
        return self._find_path_in_topology(topology, source_id, target_id, use_confidence)
    
    def _find_path_in_topology(
        self,
        topology: ClusterTopology,
        source_id: str,
        target_id: str,
        use_confidence: bool = True,
    ) -> Optional[Dict[str, Any]]:
        """
        Find optimal path between two cameras in a topology.
        
        Args:
            topology: The cluster topology.
            source_id: Source camera ID.
            target_id: Target camera ID.
            use_confidence: Weight by edge confidence.
            
        Returns:
            Path info dict or None if no path exists.
        """
        if source_id not in topology._nodes or target_id not in topology._nodes:
            return None
        
        if source_id == target_id:
            return {
                "path": [source_id],
                "total_time": 0.0,
                "confidence": 1.0,
                "hops": 0,
            }
        
        # Dijkstra's algorithm
        distances: Dict[str, float] = {source_id: 0.0}
        previous: Dict[str, Optional[str]] = {source_id: None}
        confidence_product: Dict[str, float] = {source_id: 1.0}
        
        # Priority queue: (distance, camera_id)
        pq: List[Tuple[float, str]] = [(0.0, source_id)]
        visited: Set[str] = set()
        
        while pq:
            current_dist, current_id = heapq.heappop(pq)
            
            if current_id in visited:
                continue
            visited.add(current_id)
            
            if current_id == target_id:
                break
            
            # Explore neighbors
            for neighbor_id in topology.get_neighbors(current_id):
                if neighbor_id in visited:
                    continue
                
                edge = topology.get_edge(current_id, neighbor_id)
                if not edge:
                    continue
                
                # Calculate weighted distance
                edge_cost = edge.travel_time_seconds
                if use_confidence:
                    # Penalize low-confidence edges
                    edge_cost = edge_cost / max(0.1, edge.confidence)
                
                new_dist = current_dist + edge_cost
                
                if neighbor_id not in distances or new_dist < distances[neighbor_id]:
                    distances[neighbor_id] = new_dist
                    previous[neighbor_id] = current_id
                    confidence_product[neighbor_id] = (
                        confidence_product[current_id] * edge.confidence
                    )
                    heapq.heappush(pq, (new_dist, neighbor_id))
        
        # Check if target was reached
        if target_id not in previous:
            return None
        
        # Reconstruct path
        path = []
        current = target_id
        while current is not None:
            path.append(current)
            current = previous[current]
        path.reverse()
        
        # Calculate actual travel time (without confidence weighting)
        actual_time = 0.0
        for i in range(len(path) - 1):
            edge = topology.get_edge(path[i], path[i + 1])
            if edge:
                actual_time += edge.travel_time_seconds
        
        return {
            "path": path,
            "total_time": actual_time,
            "confidence": confidence_product.get(target_id, 0.0),
            "hops": len(path) - 1,
        }
    
    def find_all_paths(
        self,
        cluster_id: str,
        source_id: str,
        max_hops: int = 3,
        max_time: float = 300.0,
    ) -> List[Dict[str, Any]]:
        """
        Find all reachable cameras within constraints.
        
        Args:
            cluster_id: Cluster to search in.
            source_id: Source camera ID.
            max_hops: Maximum number of camera transitions.
            max_time: Maximum travel time in seconds.
            
        Returns:
            List of reachable destinations with path info.
        """
        topology = self._get_topology(cluster_id)
        if not topology:
            return []
        
        return self._find_all_paths_in_topology(topology, source_id, max_hops, max_time)


class SpatialQuery:
    """
    Query cameras based on spatial and logical criteria.
    """
    
    def __init__(self, living_map: Optional[LivingMap] = None):
        """
        Initialize spatial query.
        
        Args:
            living_map: Living map instance (uses singleton if not provided).
        """
        self.living_map = living_map or get_living_map()
    
    def find_cameras_by_zone(
        self,
        cluster_id: str,
        zone_name: str,
    ) -> List[CameraNode]:
        """Find cameras covering a specific zone."""
        cluster = self.living_map.get_cluster(cluster_id)
        if not cluster:
            return []
        
        return [
            camera for camera in cluster.list_cameras()
            if zone_name in camera.coverage_zones
        ]
    
    def find_entrance_cameras(self, cluster_id: str) -> List[CameraNode]:
        """Find entrance cameras in a cluster."""
        cluster = self.living_map.get_cluster(cluster_id)
        if not cluster:
            return []
        
        from .topology import CameraType
        return [
            camera for camera in cluster.list_cameras()
            if camera.camera_type == CameraType.ENTRANCE
        ]
    
    def find_exit_cameras(self, cluster_id: str) -> List[CameraNode]:
        """Find exit cameras in a cluster."""
        cluster = self.living_map.get_cluster(cluster_id)
        if not cluster:
            return []
        
        from .topology import CameraType
        return [
            camera for camera in cluster.list_cameras()
            if camera.camera_type == CameraType.EXIT
        ]
    
    def find_neighbors_for_tracking(
        self,
        cluster_id: str,
        camera_id: str,
        elapsed_seconds: float,
        direction_hint: Optional[str] = None,
    ) -> List[NeighborResult]:
        """
        Find cameras where a tracked object might appear.
        
        Args:
            cluster_id: Cluster ID.
            camera_id: Last known camera.
            elapsed_seconds: Time since last sighting.
            direction_hint: Optional direction hint ('left', 'right', 'forward').
            
        Returns:
            List of neighbor results sorted by likelihood.
        """
        cluster = self.living_map.get_cluster(cluster_id)
        if not cluster:
            return []
        
        source_camera = cluster.get_camera(camera_id)
        if not source_camera:
            return []
        
        results = []
        path_finder = PathFinder(cluster)
        
        # Find all reachable cameras
        reachable = path_finder._find_all_paths_in_topology(
            cluster,
            camera_id,
            max_hops=3,
            max_time=elapsed_seconds * 2,  # Double elapsed time as buffer
        )
        
        for dest in reachable:
            target_camera = cluster.get_camera(dest["camera_id"])
            if not target_camera:
                continue
            
            # Calculate time window
            travel_time = dest["total_time"]
            edge = cluster.get_edge(camera_id, dest["camera_id"])
            std_dev = edge.travel_time_std if edge else travel_time * 0.2
            
            time_window = {
                "earliest": max(0, travel_time - std_dev),
                "latest": travel_time + std_dev * 2,
            }
            
            # Check if elapsed time falls in window
            in_window = time_window["earliest"] <= elapsed_seconds <= time_window["latest"] * 1.5
            
            if in_window or elapsed_seconds > travel_time:
                result = NeighborResult(
                    camera_id=dest["camera_id"],
                    camera_name=target_camera.name,
                    travel_time=travel_time,
                    confidence=dest["confidence"],
                    path=dest["path"],
                    time_window=time_window,
                )
                results.append(result)
        
        # Sort by confidence and time relevance
        results.sort(
            key=lambda r: (
                -r.confidence,
                abs(r.travel_time - elapsed_seconds),
            )
        )
        
        return results
    
    def get_cluster_overview(self, cluster_id: str) -> Dict[str, Any]:
        """Get an overview of a cluster's camera network."""
        cluster = self.living_map.get_cluster(cluster_id)
        if not cluster:
            return {"error": f"Cluster {cluster_id} not found"}
        
        cameras = cluster.list_cameras()
        
        # Categorize cameras
        from .topology import CameraType, CameraStatus
        
        by_type: Dict[str, int] = {}
        by_status: Dict[str, int] = {}
        zones: Set[str] = set()
        
        for camera in cameras:
            type_key = camera.camera_type.value
            by_type[type_key] = by_type.get(type_key, 0) + 1
            
            status_key = camera.status.value
            by_status[status_key] = by_status.get(status_key, 0) + 1
            
            zones.update(camera.coverage_zones)
        
        # Calculate connectivity
        total_edges = len(cluster._edges)
        avg_neighbors = (
            sum(len(n) for n in cluster._adjacency.values()) / len(cameras)
            if cameras else 0
        )
        
        return {
            "cluster_id": cluster_id,
            "cluster_name": cluster.name,
            "camera_count": len(cameras),
            "edge_count": total_edges,
            "average_neighbors": round(avg_neighbors, 2),
            "cameras_by_type": by_type,
            "cameras_by_status": by_status,
            "coverage_zones": list(zones),
        }
