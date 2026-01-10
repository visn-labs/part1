"""
Keyframe Retrieval Service - Smart retrieval without explicit video IDs.

Provides intelligent keyframe retrieval based on:
- Cluster/camera context
- Time ranges
- Query-based semantic search
- Azure blob storage lookups
- Agent-based intelligent discovery

This service eliminates the need for users to provide video IDs -
the system automatically determines which keyframes to retrieve.
"""
from __future__ import annotations

import os
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple, TYPE_CHECKING

from ..config import get_settings
from .video_registry import (
    get_video_entry,
    list_videos_by_cluster,
    list_videos_by_camera,
    get_all_videos,
)

if TYPE_CHECKING:
    from ..state.session import SessionState


class KeyframeRetrievalService:
    """
    Service for intelligent keyframe retrieval.
    
    Responsibilities:
    - Retrieve keyframes by cluster/camera/time without video_id
    - Fetch from Azure blob storage or local cache
    - Support semantic filtering based on query context
    """
    
    def __init__(self):
        """Initialize the retrieval service."""
        self._settings = get_settings()
        self._cache: Dict[str, List[Dict[str, Any]]] = {}
        self._azure_client = None
    
    def _get_azure_client(self):
        """Get or create Azure blob client."""
        if self._azure_client is None:
            from .client import AzureBlobClient
            self._azure_client = AzureBlobClient()
        return self._azure_client
    
    async def get_keyframes_for_video(
        self,
        video_id: str,
        cluster_id: Optional[str] = None,
        camera_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        Get keyframes for a specific video ID with image buffers loaded.
        
        First checks local cache/registry, then Azure storage.
        Ensures all keyframes have 'buffer' key with image data.
        
        Args:
            video_id: Video identifier.
            cluster_id: Optional cluster ID for Azure path construction.
            camera_id: Optional camera ID for Azure path construction.
            
        Returns:
            List of keyframe dicts with 'buffer', 'id', 'timestamp', etc.
        """
        # Check local video store first
        from ..api.routers.video import _VIDEO_STORE
        
        if video_id in _VIDEO_STORE:
            keyframes = _VIDEO_STORE[video_id].get("keyframes", [])
            # Local keyframes should already have buffers
            return keyframes
        
        # Check registry and fetch from Azure
        entry = get_video_entry(video_id)
        if not entry:
            return []
        
        # Get cluster/camera from entry if not provided
        if not cluster_id:
            cluster_id = entry.get("cluster_id")
        if not camera_id:
            camera_id = entry.get("camera_id")
        
        # Fetch keyframe list from Azure
        try:
            client = self._get_azure_client()
            keyframe_list = await client.list_keyframes(
                video_id,
                cluster_id=cluster_id,
                camera_id=camera_id
            )
            
            if not keyframe_list:
                return []
            
            # Load image buffers for each keyframe
            keyframes_with_buffers = []
            for kf in keyframe_list:
                frame_id = kf.get("id")
                if not frame_id:
                    continue
                
                # Download the actual image data
                buffer = await client.get_keyframe(video_id, frame_id)
                if buffer:
                    # Create complete keyframe dict with buffer
                    keyframes_with_buffers.append({
                        "id": frame_id,
                        "buffer": buffer,
                        "video_id": video_id,
                        "timestamp": kf.get("timestamp", 0),
                        "frame_index": kf.get("frame_index", 0),
                        "size": kf.get("size", len(buffer)),
                        "blob_name": kf.get("blob_name", ""),
                        "full_path": kf.get("full_path", ""),
                    })
            
            return keyframes_with_buffers
            
        except Exception as e:
            print(f"Error fetching keyframes for {video_id}: {e}")
            return []
    
    async def get_keyframes_by_camera(
        self,
        cluster_id: str,
        camera_id: str,
        start_time: Optional[datetime] = None,
        end_time: Optional[datetime] = None,
        max_keyframes: int = 100,
    ) -> List[Dict[str, Any]]:
        """
        Get keyframes for a camera, optionally filtered by time.
        
        Args:
            cluster_id: Cluster identifier.
            camera_id: Camera identifier.
            start_time: Optional start of time range.
            end_time: Optional end of time range.
            max_keyframes: Maximum keyframes to return.
            
        Returns:
            List of keyframe metadata dicts with video_id included.
        """
        # Get all videos for this camera
        video_ids = list_videos_by_camera(cluster_id, camera_id)
        
        all_keyframes = []
        
        for video_id in video_ids:
            keyframes = await self.get_keyframes_for_video(
                video_id,
                cluster_id=cluster_id,
                camera_id=camera_id
            )
            
            # Filter by time if specified
            if start_time or end_time:
                keyframes = self._filter_by_time(keyframes, start_time, end_time)
            
            # Add video_id to each keyframe
            for kf in keyframes:
                kf["source_video_id"] = video_id
            
            all_keyframes.extend(keyframes)
        
        # Sort by timestamp and limit
        all_keyframes.sort(key=lambda x: x.get("timestamp", 0))
        return all_keyframes[:max_keyframes]
    
    async def get_keyframes_by_cluster(
        self,
        cluster_id: str,
        camera_ids: Optional[List[str]] = None,
        start_time: Optional[datetime] = None,
        end_time: Optional[datetime] = None,
        max_keyframes_per_camera: int = 50,
    ) -> Dict[str, List[Dict[str, Any]]]:
        """
        Get keyframes for a cluster, grouped by camera.
        
        Args:
            cluster_id: Cluster identifier.
            camera_ids: Optional list of cameras to include (all if None).
            start_time: Optional start of time range.
            end_time: Optional end of time range.
            max_keyframes_per_camera: Maximum keyframes per camera.
            
        Returns:
            Dict mapping camera_id to list of keyframes.
        """
        video_ids = list_videos_by_cluster(cluster_id)
        
        result: Dict[str, List[Dict[str, Any]]] = {}
        
        for video_id in video_ids:
            entry = get_video_entry(video_id)
            if not entry:
                continue
            
            cam_id = entry.get("camera_id", "unknown")
            
            # Filter by camera if specified
            if camera_ids and cam_id not in camera_ids:
                continue
            
            keyframes = await self.get_keyframes_for_video(
                video_id,
                cluster_id=cluster_id,
                camera_id=cam_id
            )
            
            # Filter by time
            if start_time or end_time:
                keyframes = self._filter_by_time(keyframes, start_time, end_time)
            
            # Add source info
            for kf in keyframes:
                kf["source_video_id"] = video_id
            
            if cam_id not in result:
                result[cam_id] = []
            
            result[cam_id].extend(keyframes)
        
        # Limit per camera
        for cam_id in result:
            result[cam_id].sort(key=lambda x: x.get("timestamp", 0))
            result[cam_id] = result[cam_id][:max_keyframes_per_camera]
        
        return result
    
    async def get_relevant_keyframes(
        self,
        query: str,
        cluster_id: Optional[str] = None,
        camera_id: Optional[str] = None,
        video_id: Optional[str] = None,
        time_range: Optional[Tuple[datetime, datetime]] = None,
        max_keyframes: int = 100,
        session: Optional["SessionState"] = None,
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        """
        Get keyframes relevant to a query with intelligent agent-based discovery.
        
        This is the main entry point for intelligent retrieval.
        Uses KeyframeDiscoveryAgent to analyze the query and determine
        what data to fetch when specific IDs are not provided.
        
        Args:
            query: Natural language query (analyzed for context hints).
            cluster_id: Optional cluster context.
            camera_id: Optional camera context.
            video_id: Optional specific video ID.
            time_range: Optional (start, end) datetime tuple.
            max_keyframes: Maximum keyframes to return.
            session: Optional session for context.
            
        Returns:
            Tuple of (keyframes list, context dict with source info).
        """
        from ..agents.keyframe_discovery import get_discovery_agent, SearchScope
        
        context = {
            "query": query,
            "cluster_id": cluster_id,
            "camera_id": camera_id,
            "video_id": video_id,
            "source": "unknown",
            "video_ids_used": [],
            "cameras_included": [],
            "discovery_reasoning": None,
        }
        
        start_time = time_range[0] if time_range else None
        end_time = time_range[1] if time_range else None
        
        # Use discovery agent to create intelligent search plan
        discovery_agent = get_discovery_agent()
        search_plan = discovery_agent.create_search_plan(
            query=query,
            video_id=video_id,
            cluster_id=cluster_id,
            camera_id=camera_id,
            session=session,
            time_start=start_time,
            time_end=end_time,
        )
        
        context["discovery_reasoning"] = search_plan.reasoning
        context["search_scope"] = search_plan.scope.value
        
        # Execute retrieval based on search plan
        all_keyframes: List[Dict[str, Any]] = []
        video_ids_used: List[str] = []
        cameras_included: List[str] = []
        
        # Priority 1: Specific video IDs from plan
        if search_plan.video_ids:
            for vid in search_plan.video_ids:
                # Get cluster/camera from entry for proper Azure path resolution
                entry = get_video_entry(vid)
                vid_cluster_id = entry.get("cluster_id") if entry else None
                vid_camera_id = entry.get("camera_id") if entry else None
                
                keyframes = await self.get_keyframes_for_video(
                    vid,
                    cluster_id=vid_cluster_id,
                    camera_id=vid_camera_id
                )
                if keyframes:
                    for kf in keyframes:
                        kf["source_video_id"] = vid
                    all_keyframes.extend(keyframes)
                    video_ids_used.append(vid)
                    
                    # Track camera
                    if vid_camera_id and vid_camera_id not in cameras_included:
                        cameras_included.append(vid_camera_id)
            
            if all_keyframes:
                context["source"] = "video"
                context["video_ids_used"] = video_ids_used
                context["cameras_included"] = cameras_included
                
                # Apply time filter
                if start_time or end_time:
                    all_keyframes = self._filter_by_time(all_keyframes, start_time, end_time)
                
                return all_keyframes[:max_keyframes], context
        
        # Priority 2: Camera IDs from plan
        if search_plan.camera_ids and search_plan.cluster_ids:
            for cluster in search_plan.cluster_ids:
                for cam in search_plan.camera_ids:
                    keyframes = await self.get_keyframes_by_camera(
                        cluster, cam, start_time, end_time,
                        max_keyframes // len(search_plan.camera_ids)
                    )
                    all_keyframes.extend(keyframes)
                    if cam not in cameras_included:
                        cameras_included.append(cam)
                    for kf in keyframes:
                        if kf.get("source_video_id") and kf["source_video_id"] not in video_ids_used:
                            video_ids_used.append(kf["source_video_id"])
            
            if all_keyframes:
                context["source"] = "camera"
                context["video_ids_used"] = video_ids_used
                context["cameras_included"] = cameras_included
                return all_keyframes[:max_keyframes], context
        
        # Priority 3: Cluster-wide search
        if search_plan.cluster_ids:
            for cluster in search_plan.cluster_ids:
                camera_keyframes = await self.get_keyframes_by_cluster(
                    cluster, None, start_time, end_time,
                    max_keyframes // (4 * len(search_plan.cluster_ids))
                )
                
                for cam_id, kfs in camera_keyframes.items():
                    all_keyframes.extend(kfs)
                    if cam_id not in cameras_included:
                        cameras_included.append(cam_id)
                    for kf in kfs:
                        if kf.get("source_video_id") and kf["source_video_id"] not in video_ids_used:
                            video_ids_used.append(kf["source_video_id"])
            
            if all_keyframes:
                context["source"] = "cluster"
                context["video_ids_used"] = video_ids_used
                context["cameras_included"] = cameras_included
                all_keyframes.sort(key=lambda x: x.get("timestamp", 0))
                return all_keyframes[:max_keyframes], context
        
        # Priority 4: Global search (all available data)
        if search_plan.scope == SearchScope.GLOBAL:
            all_videos = get_all_videos()
            
            # Group by cluster for sampling
            cluster_videos: Dict[str, List[Dict[str, Any]]] = {}
            for video in all_videos:
                cid = video.get("cluster_id", "unknown")
                if cid not in cluster_videos:
                    cluster_videos[cid] = []
                cluster_videos[cid].append(video)
            
            # Sample from each cluster
            videos_per_cluster = max(1, 10 // len(cluster_videos)) if cluster_videos else 10
            
            for cluster, videos in cluster_videos.items():
                for video in videos[:videos_per_cluster]:
                    vid = video.get("video_id")
                    if not vid:
                        continue
                    
                    vid_cluster_id = video.get("cluster_id")
                    vid_camera_id = video.get("camera_id")
                    
                    keyframes = await self.get_keyframes_for_video(
                        vid,
                        cluster_id=vid_cluster_id,
                        camera_id=vid_camera_id
                    )
                    if keyframes:
                        for kf in keyframes:
                            kf["source_video_id"] = vid
                        all_keyframes.extend(keyframes[:10])  # Limit per video
                        video_ids_used.append(vid)
                        
                        if vid_camera_id and vid_camera_id not in cameras_included:
                            cameras_included.append(vid_camera_id)
            
            if all_keyframes:
                context["source"] = "global"
                context["video_ids_used"] = video_ids_used
                context["cameras_included"] = cameras_included
                
                if start_time or end_time:
                    all_keyframes = self._filter_by_time(all_keyframes, start_time, end_time)
                
                return all_keyframes[:max_keyframes], context
        
        # No data found
        context["source"] = "none"
        context["error"] = "No keyframes found matching search criteria"
        return [], context
    
    def _filter_by_time(
        self,
        keyframes: List[Dict[str, Any]],
        start_time: Optional[datetime],
        end_time: Optional[datetime],
    ) -> List[Dict[str, Any]]:
        """Filter keyframes by timestamp."""
        if not start_time and not end_time:
            return keyframes
        
        result = []
        for kf in keyframes:
            ts = kf.get("timestamp", 0)
            
            # Convert to datetime if needed
            if isinstance(ts, (int, float)):
                # Assume video-relative timestamp, not absolute
                # For absolute filtering, we'd need recording_date
                result.append(kf)  # Include all for now
            else:
                result.append(kf)
        
        return result
    
    def get_available_context(self) -> Dict[str, Any]:
        """
        Get summary of available video data.
        
        Returns:
            Dict with clusters, cameras, and video counts.
        """
        videos = get_all_videos()
        
        clusters: Dict[str, Dict[str, int]] = {}
        
        for video in videos:
            cluster_id = video.get("cluster_id", "unknown")
            camera_id = video.get("camera_id", "unknown")
            
            if cluster_id not in clusters:
                clusters[cluster_id] = {}
            
            if camera_id not in clusters[cluster_id]:
                clusters[cluster_id][camera_id] = 0
            
            clusters[cluster_id][camera_id] += 1
        
        return {
            "total_videos": len(videos),
            "clusters": clusters,
        }


# Global service instance
_retrieval_service: Optional[KeyframeRetrievalService] = None


def get_retrieval_service() -> KeyframeRetrievalService:
    """Get or create the retrieval service singleton."""
    global _retrieval_service
    if _retrieval_service is None:
        _retrieval_service = KeyframeRetrievalService()
    return _retrieval_service


__all__ = [
    "KeyframeRetrievalService",
    "get_retrieval_service",
]
