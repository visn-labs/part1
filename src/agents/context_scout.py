"""
Context Scout Agent - Spatiotemporal search space planner.

The Context Scout:
1. Receives tracking/search requests from Orchestrator
2. Consults the Living Map for camera topology
3. Computes reachable cameras within time windows
4. Generates (CameraID, StartTime, EndTime) retrieval tuples
5. Uses visual memory for entity tracking hints
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple

from ..config import get_settings
from ..state.global_state import get_global_state
from ..state.session import SessionState
from ..state.memory import VisualMemory
from ..living_map.topology import LivingMap
from ..living_map.traversal import PathFinder, SpatialQuery, NeighborResult


@dataclass
class SearchWindow:
    """
    A spatiotemporal search window for keyframe retrieval.
    """
    
    camera_id: str
    """Camera to search."""
    
    cluster_id: str
    """Cluster containing the camera."""
    
    start_time: datetime
    """Start of search window."""
    
    end_time: datetime
    """End of search window."""
    
    priority: int = 1
    """Search priority (1 = highest)."""
    
    confidence: float = 1.0
    """Confidence that target may be in this window."""
    
    travel_time_from_origin: float = 0.0
    """Travel time from origin camera (seconds)."""
    
    reason: str = ""
    """Why this window was selected."""
    
    @property
    def duration_seconds(self) -> float:
        """Duration of the search window."""
        return (self.end_time - self.start_time).total_seconds()
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "camera_id": self.camera_id,
            "cluster_id": self.cluster_id,
            "start_time": self.start_time.isoformat(),
            "end_time": self.end_time.isoformat(),
            "duration_seconds": self.duration_seconds,
            "priority": self.priority,
            "confidence": self.confidence,
            "travel_time_from_origin": self.travel_time_from_origin,
            "reason": self.reason,
        }


@dataclass
class SpatiotemporalQuery:
    """
    A spatiotemporal search query definition.
    """
    
    origin_cluster: str
    """Cluster where entity was last seen."""
    
    origin_camera: str
    """Camera where entity was last seen."""
    
    origin_time: datetime
    """Time when entity was last seen."""
    
    entity_description: str
    """Description of entity being searched."""
    
    direction: str = "forward"
    """Search direction: 'forward', 'backward', or 'both'."""
    
    max_travel_time: float = 300.0
    """Maximum travel time to consider (seconds)."""
    
    max_cameras: int = 10
    """Maximum cameras to include in search."""
    
    time_buffer: float = 60.0
    """Buffer time before/after expected arrival (seconds)."""
    
    entity_tokens: List[str] = field(default_factory=list)
    """Event tokens from vector store for this entity."""
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "origin_cluster": self.origin_cluster,
            "origin_camera": self.origin_camera,
            "origin_time": self.origin_time.isoformat(),
            "entity_description": self.entity_description,
            "direction": self.direction,
            "max_travel_time": self.max_travel_time,
            "max_cameras": self.max_cameras,
            "time_buffer": self.time_buffer,
            "entity_tokens": self.entity_tokens,
        }


class ContextScoutAgent:
    """
    Agent that plans spatiotemporal search spaces for object tracking.
    
    Uses the Living Map topology and Visual Memory to intelligently
    determine where and when to search for entities across cameras.
    """
    
    def __init__(self):
        """Initialize the Context Scout."""
        self.settings = get_settings()
        self.global_state = get_global_state()
        self.living_map = LivingMap()
        self.path_finder = PathFinder(self.living_map)
        self.spatial_query = SpatialQuery(self.living_map)
    
    def _ensure_topology_from_registry(self, cluster_id: str) -> bool:
        """
        Ensure cluster topology exists by building from video registry if needed.
        
        Args:
            cluster_id: Cluster to ensure topology for.
            
        Returns:
            True if topology is available (existing or newly built).
        """
        from ..storage.video_registry import list_videos_by_cluster, get_video_entry
        from ..living_map.topology import CameraNode, CameraStatus
        
        # Check if topology already exists
        topology = self.living_map.get_cluster_topology(cluster_id)
        if topology and topology.camera_count > 0:
            return True
        
        # Try to build from video registry
        video_ids = list_videos_by_cluster(cluster_id)
        if not video_ids:
            return False
        
        # Ensure cluster exists
        topology = self.living_map.ensure_cluster(cluster_id, name=cluster_id)
        
        # Add cameras from video entries
        cameras_added = set()
        for vid in video_ids:
            entry = get_video_entry(vid)
            if entry and entry.get("camera_id"):
                camera_id = entry["camera_id"]
                if camera_id not in cameras_added:
                    # Add camera to topology if not present
                    if not topology.get_camera(camera_id):
                        camera_node = CameraNode(
                            camera_id=camera_id,
                            cluster_id=cluster_id,
                            name=camera_id,
                            status=CameraStatus.ACTIVE,
                        )
                        topology.add_camera(camera_node)
                    cameras_added.add(camera_id)
        
        # Add basic edges between cameras (assume they're connected)
        # Use a default travel time of 30 seconds between cameras
        camera_list = list(cameras_added)
        for i, cam1 in enumerate(camera_list):
            for cam2 in camera_list[i+1:]:
                topology.add_edge(cam1, cam2, travel_time_seconds=30.0, bidirectional=True)
        
        return len(cameras_added) > 0
    
    def plan_tracking_search(
        self,
        query: SpatiotemporalQuery,
        session: Optional[SessionState] = None,
    ) -> List[SearchWindow]:
        """
        Plan search windows for entity tracking.
        
        Args:
            query: Spatiotemporal query specification.
            session: Optional session for context.
            
        Returns:
            List of SearchWindow objects ordered by priority.
        """
        search_windows = []
        
        # Ensure topology exists (build from registry if needed)
        self._ensure_topology_from_registry(query.origin_cluster)
        
        # Get cluster topology
        topology = self.living_map.get_cluster_topology(query.origin_cluster)
        if not topology or topology.camera_count == 0:
            # Still no topology available, return origin-only search
            return [SearchWindow(
                camera_id=query.origin_camera,
                cluster_id=query.origin_cluster,
                start_time=query.origin_time - timedelta(seconds=query.time_buffer),
                end_time=query.origin_time + timedelta(seconds=query.time_buffer),
                priority=1,
                confidence=1.0,
                reason="Origin camera (no topology available - upload videos to this cluster)",
            )]
        
        # Get reachable cameras with travel times
        reachable = self.path_finder.find_reachable_cameras(
            cluster_id=query.origin_cluster,
            source_camera_id=query.origin_camera,
            max_travel_time=query.max_travel_time,
        )
        
        # Origin camera always first
        search_windows.append(SearchWindow(
            camera_id=query.origin_camera,
            cluster_id=query.origin_cluster,
            start_time=query.origin_time - timedelta(seconds=query.time_buffer),
            end_time=query.origin_time + timedelta(seconds=query.time_buffer),
            priority=1,
            confidence=1.0,
            travel_time_from_origin=0.0,
            reason="Origin camera",
        ))
        
        # Add reachable cameras with calculated time windows
        priority = 2
        for camera_id, travel_time, path_confidence in reachable[:query.max_cameras - 1]:
            if camera_id == query.origin_camera:
                continue
            
            # Calculate time window based on direction
            if query.direction == "forward":
                expected_arrival = query.origin_time + timedelta(seconds=travel_time)
                start = expected_arrival - timedelta(seconds=query.time_buffer)
                end = expected_arrival + timedelta(seconds=query.time_buffer)
            elif query.direction == "backward":
                expected_departure = query.origin_time - timedelta(seconds=travel_time)
                start = expected_departure - timedelta(seconds=query.time_buffer)
                end = expected_departure + timedelta(seconds=query.time_buffer)
            else:  # both directions
                start = query.origin_time - timedelta(seconds=travel_time + query.time_buffer)
                end = query.origin_time + timedelta(seconds=travel_time + query.time_buffer)
            
            search_windows.append(SearchWindow(
                camera_id=camera_id,
                cluster_id=query.origin_cluster,
                start_time=start,
                end_time=end,
                priority=priority,
                confidence=path_confidence,
                travel_time_from_origin=travel_time,
                reason=f"Reachable in ~{travel_time:.0f}s",
            ))
            priority += 1
        
        # Check visual memory for hints
        if session:
            memory_hints = self._get_memory_hints(query, session)
            for hint in memory_hints:
                # Boost priority of cameras with matching entity observations
                for window in search_windows:
                    if window.camera_id == hint["camera_id"]:
                        window.confidence = min(1.0, window.confidence + 0.3)
                        window.reason += f" | Memory hint: {hint['reason']}"
        
        # Sort by priority then confidence
        search_windows.sort(key=lambda w: (w.priority, -w.confidence))
        
        return search_windows
    
    def _get_memory_hints(
        self,
        query: SpatiotemporalQuery,
        session: SessionState,
    ) -> List[Dict[str, Any]]:
        """Get hints from visual memory about entity sightings."""
        hints = []
        
        visual_memory = self.global_state.visual_memory
        
        # Search by entity tokens if available
        if query.entity_tokens:
            for token in query.entity_tokens:
                entries = visual_memory.query_by_token(token)
                for entry in entries:
                    # Check if within time window
                    entry_time = datetime.fromisoformat(entry.timestamp)
                    time_diff = abs((entry_time - query.origin_time).total_seconds())
                    if time_diff <= query.max_travel_time:
                        hints.append({
                            "camera_id": entry.camera_id,
                            "time": entry.timestamp,
                            "reason": f"Token '{token}' seen",
                        })
        
        # Search by entity description in entities list
        for entity in query.entity_description.lower().split():
            if len(entity) > 3:  # Skip short words
                entries = visual_memory.query_by_entity(entity)
                for entry in entries:
                    entry_time = datetime.fromisoformat(entry.timestamp)
                    time_diff = abs((entry_time - query.origin_time).total_seconds())
                    if time_diff <= query.max_travel_time:
                        hints.append({
                            "camera_id": entry.camera_id,
                            "time": entry.timestamp,
                            "reason": f"Entity '{entity}' seen",
                        })
        
        return hints
    
    def plan_area_search(
        self,
        cluster_id: str,
        center_camera: str,
        search_radius_seconds: float,
        search_time: datetime,
        duration_seconds: float = 300.0,
    ) -> List[SearchWindow]:
        """
        Plan search windows for an area around a camera.
        
        Args:
            cluster_id: Cluster to search.
            center_camera: Center of search area.
            search_radius_seconds: Travel time radius.
            search_time: Center time of search.
            duration_seconds: Total search duration.
            
        Returns:
            List of SearchWindow objects.
        """
        search_windows = []
        
        # Get neighbors within radius
        result = self.spatial_query.get_neighbors_for_tracking(
            cluster_id=cluster_id,
            camera_id=center_camera,
            max_travel_time=search_radius_seconds,
        )
        
        half_duration = duration_seconds / 2
        start = search_time - timedelta(seconds=half_duration)
        end = search_time + timedelta(seconds=half_duration)
        
        # Add center camera
        search_windows.append(SearchWindow(
            camera_id=center_camera,
            cluster_id=cluster_id,
            start_time=start,
            end_time=end,
            priority=1,
            confidence=1.0,
            reason="Search center",
        ))
        
        # Add neighbors
        priority = 2
        for neighbor in result.neighbors:
            search_windows.append(SearchWindow(
                camera_id=neighbor.camera_id,
                cluster_id=cluster_id,
                start_time=start,
                end_time=end,
                priority=priority,
                confidence=neighbor.confidence,
                travel_time_from_origin=neighbor.travel_time,
                reason=f"Neighbor {neighbor.travel_time:.0f}s away",
            ))
            priority += 1
        
        return search_windows
    
    def plan_entrance_exit_search(
        self,
        cluster_id: str,
        search_time: datetime,
        duration_seconds: float = 600.0,
    ) -> List[SearchWindow]:
        """
        Plan search focused on entrance/exit cameras.
        
        Useful for tracking entities entering or leaving.
        
        Args:
            cluster_id: Cluster to search.
            search_time: Time to search around.
            duration_seconds: Search duration.
            
        Returns:
            List of SearchWindow objects.
        """
        search_windows = []
        
        # Get entrance/exit cameras
        entry_exit = self.spatial_query.get_entrance_exit_cameras(cluster_id)
        
        half_duration = duration_seconds / 2
        start = search_time - timedelta(seconds=half_duration)
        end = search_time + timedelta(seconds=half_duration)
        
        priority = 1
        for camera in entry_exit:
            cam_type = camera.get("camera_type", "")
            search_windows.append(SearchWindow(
                camera_id=camera["camera_id"],
                cluster_id=cluster_id,
                start_time=start,
                end_time=end,
                priority=priority,
                confidence=0.8,
                reason=f"Entry/exit camera: {cam_type}",
            ))
            priority += 1
        
        return search_windows
    
    def refine_search_from_observation(
        self,
        original_query: SpatiotemporalQuery,
        observation_camera: str,
        observation_time: datetime,
        observation_direction: Optional[str] = None,
        session: Optional[SessionState] = None,
    ) -> List[SearchWindow]:
        """
        Refine search based on a new observation.
        
        Called when entity is spotted in a camera, to update
        the search space for continued tracking.
        
        Args:
            original_query: Original tracking query.
            observation_camera: Camera where entity was spotted.
            observation_time: Time of observation.
            observation_direction: Movement direction if known.
            session: Optional session state.
            
        Returns:
            Refined list of SearchWindow objects.
        """
        # Create new query centered on observation
        refined_query = SpatiotemporalQuery(
            origin_cluster=original_query.origin_cluster,
            origin_camera=observation_camera,
            origin_time=observation_time,
            entity_description=original_query.entity_description,
            direction=original_query.direction,
            max_travel_time=original_query.max_travel_time,
            max_cameras=original_query.max_cameras,
            time_buffer=original_query.time_buffer * 0.8,  # Tighter buffer
            entity_tokens=original_query.entity_tokens,
        )
        
        # If we have direction hint, adjust search
        if observation_direction:
            # Get directional neighbors
            neighbors = self.spatial_query.get_directional_neighbors(
                cluster_id=original_query.origin_cluster,
                camera_id=observation_camera,
                direction=observation_direction,
            )
            # Boost confidence for cameras in observed direction
            windows = self.plan_tracking_search(refined_query, session)
            for window in windows:
                if window.camera_id in neighbors:
                    window.confidence = min(1.0, window.confidence + 0.2)
            return windows
        
        return self.plan_tracking_search(refined_query, session)
    
    def estimate_search_cost(
        self,
        windows: List[SearchWindow],
    ) -> Dict[str, Any]:
        """
        Estimate computational cost of a search plan.
        
        Args:
            windows: Search windows to estimate.
            
        Returns:
            Cost estimate dict.
        """
        total_duration = sum(w.duration_seconds for w in windows)
        num_cameras = len(set(w.camera_id for w in windows))
        
        # Estimate keyframes based on typical 1 keyframe per 5 seconds
        estimated_keyframes = total_duration / 5
        
        # Estimate grids needed
        grid_size = self.settings.default_grid_size
        frames_per_grid = grid_size * grid_size
        estimated_grids = (estimated_keyframes + frames_per_grid - 1) // frames_per_grid
        
        return {
            "total_duration_seconds": total_duration,
            "num_cameras": num_cameras,
            "num_windows": len(windows),
            "estimated_keyframes": estimated_keyframes,
            "estimated_grids": estimated_grids,
            "exceeds_batch_limit": estimated_grids > 5,
        }
    
    def optimize_search_windows(
        self,
        windows: List[SearchWindow],
        max_grids: int = 5,
    ) -> List[SearchWindow]:
        """
        Optimize search windows to fit within grid budget.
        
        Args:
            windows: Original search windows.
            max_grids: Maximum grids available.
            
        Returns:
            Optimized list of SearchWindow objects.
        """
        cost = self.estimate_search_cost(windows)
        
        if cost["estimated_grids"] <= max_grids:
            return windows
        
        # Need to reduce scope
        # Strategy: Reduce time windows for lower priority searches
        optimized = []
        grids_used = 0
        grid_size = self.settings.default_grid_size
        frames_per_grid = grid_size * grid_size
        
        for window in sorted(windows, key=lambda w: (w.priority, -w.confidence)):
            window_frames = window.duration_seconds / 5
            window_grids = (window_frames + frames_per_grid - 1) // frames_per_grid
            
            if grids_used + window_grids <= max_grids:
                optimized.append(window)
                grids_used += window_grids
            else:
                # Try reducing window duration
                remaining_grids = max_grids - grids_used
                if remaining_grids > 0:
                    max_frames = remaining_grids * frames_per_grid
                    max_duration = max_frames * 5
                    
                    if max_duration >= 30:  # At least 30 seconds
                        # Shrink window centered on original
                        center = window.start_time + timedelta(
                            seconds=window.duration_seconds / 2
                        )
                        half_new = max_duration / 2
                        
                        reduced = SearchWindow(
                            camera_id=window.camera_id,
                            cluster_id=window.cluster_id,
                            start_time=center - timedelta(seconds=half_new),
                            end_time=center + timedelta(seconds=half_new),
                            priority=window.priority,
                            confidence=window.confidence * 0.9,  # Lower due to reduction
                            travel_time_from_origin=window.travel_time_from_origin,
                            reason=window.reason + " (reduced)",
                        )
                        optimized.append(reduced)
                        grids_used += remaining_grids
        
        return optimized
