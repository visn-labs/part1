"""
Video Registry - Persistent mapping of videos to Azure keyframe storage.

Provides consistent video IDs that are deterministic based on:
- cluster_id
- camera_id
- video file content hash (SHA256 of first 10MB + file size)

This ensures:
1. Same video always gets same video_id
2. Video IDs map directly to Azure blob paths
3. Keyframes can be retrieved across sessions
"""
from __future__ import annotations

import hashlib
import json
import os
import pathlib
from typing import Any, Dict, List, Optional

from ..config import get_settings

# In-memory registry (persisted to Azure Blob or local file)
_REGISTRY: Dict[str, Dict[str, Any]] = {}
_REGISTRY_LOADED = False


def _compute_video_hash(video_path: str, chunk_size: int = 10 * 1024 * 1024) -> str:
    """
    Compute deterministic hash for a video file.
    
    Uses SHA256 of first 10MB + file size for efficiency on large files.
    
    Args:
        video_path: Path to video file.
        chunk_size: Bytes to read for hashing (default 10MB).
        
    Returns:
        Hex hash string (first 16 chars of SHA256).
    """
    if not os.path.isfile(video_path):
        raise FileNotFoundError(f"Video file not found: {video_path}")
    
    file_size = os.path.getsize(video_path)
    hasher = hashlib.sha256()
    
    with open(video_path, "rb") as f:
        data = f.read(chunk_size)
        hasher.update(data)
    
    # Include file size in hash for additional uniqueness
    hasher.update(str(file_size).encode())
    
    return hasher.hexdigest()[:16]


def generate_video_id(
    video_path: str,
    cluster_id: str,
    camera_id: str,
) -> str:
    """
    Generate consistent, deterministic video ID.
    
    Format: {cluster_id}_{camera_id}_{video_hash}
    
    This ensures:
    - Same video file always produces same ID
    - ID encodes spatial context (cluster/camera)
    - ID is valid Azure blob path component
    
    Args:
        video_path: Path to video file.
        cluster_id: Cluster identifier.
        camera_id: Camera identifier.
        
    Returns:
        Deterministic video ID string.
    """
    # Sanitize IDs for use in blob paths
    cluster_safe = cluster_id.replace(" ", "_").replace("/", "_")
    camera_safe = camera_id.replace(" ", "_").replace("/", "_")
    
    # Compute content-based hash
    video_hash = _compute_video_hash(video_path)
    
    return f"{cluster_safe}_{camera_safe}_{video_hash}"


def get_blob_prefix(video_id: str, cluster_id: Optional[str] = None, camera_id: Optional[str] = None) -> str:
    """
    Get Azure blob prefix for a video ID.
    
    Structure: <prefix>/<cluster>/<camera>/<video_id>/keyframes
    
    Args:
        video_id: Video identifier.
        cluster_id: Optional cluster ID (extracted from video_id if not provided).
        camera_id: Optional camera ID (extracted from video_id if not provided).
        
    Returns:
        Blob prefix string.
    """
    settings = get_settings()
    
    # If cluster/camera not provided, try to extract from video_id
    if not cluster_id or not camera_id:
        parts = video_id.rsplit("_", 1)
        if len(parts) >= 2:
            cluster_camera = parts[0]
            if "_" in cluster_camera:
                extracted_cluster, extracted_camera = cluster_camera.rsplit("_", 1)
                cluster_id = cluster_id or extracted_cluster
                camera_id = camera_id or extracted_camera
            else:
                cluster_id = cluster_id or cluster_camera
                camera_id = camera_id or "default"
        else:
            cluster_id = cluster_id or video_id
            camera_id = camera_id or "default"
    
    return f"{settings.azure_blob_folder_prefix}/{cluster_id}/{camera_id}/{video_id}/keyframes"


def register_video(
    video_id: str,
    video_path: str,
    cluster_id: str,
    camera_id: str,
    keyframe_count: int,
    metadata: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Register a video in the persistent registry.
    
    Args:
        video_id: Consistent video identifier.
        video_path: Original video path.
        cluster_id: Cluster identifier.
        camera_id: Camera identifier.
        keyframe_count: Number of keyframes extracted.
        metadata: Optional additional metadata.
        
    Returns:
        Registry entry dict.
    """
    import time
    
    entry = {
        "video_id": video_id,
        "video_path": video_path,
        "cluster_id": cluster_id,
        "camera_id": camera_id,
        "keyframe_count": keyframe_count,
        "blob_prefix": get_blob_prefix(video_id),
        "registered_at": time.time(),
        "metadata": metadata or {},
    }
    
    _REGISTRY[video_id] = entry
    
    # Also index by cluster/camera for quick lookup
    cluster_key = f"cluster:{cluster_id}"
    camera_key = f"camera:{cluster_id}:{camera_id}"
    
    if cluster_key not in _REGISTRY:
        _REGISTRY[cluster_key] = {"videos": []}
    if video_id not in _REGISTRY[cluster_key]["videos"]:
        _REGISTRY[cluster_key]["videos"].append(video_id)
    
    if camera_key not in _REGISTRY:
        _REGISTRY[camera_key] = {"videos": []}
    if video_id not in _REGISTRY[camera_key]["videos"]:
        _REGISTRY[camera_key]["videos"].append(video_id)
    
    # Update LivingMap topology with this cluster/camera
    # This ensures the spatial topology stays in sync with the video registry
    try:
        from ..living_map.topology import LivingMap, CameraNode, CameraStatus
        living_map = LivingMap()
        cluster_topology = living_map.ensure_cluster(cluster_id, name=cluster_id)
        
        # Add camera to topology if not already present
        if not cluster_topology.get_camera(camera_id):
            camera_node = CameraNode(
                camera_id=camera_id,
                cluster_id=cluster_id,
                name=camera_id,
                status=CameraStatus.ACTIVE,
            )
            cluster_topology.add_camera(camera_node)
    except Exception:
        # Don't fail video registration if topology update fails
        pass
    
    return entry


def get_video_entry(video_id: str) -> Optional[Dict[str, Any]]:
    """
    Get video registry entry.
    
    Args:
        video_id: Video identifier.
        
    Returns:
        Registry entry or None.
    """
    return _REGISTRY.get(video_id)


def list_videos_by_cluster(cluster_id: str) -> List[str]:
    """
    List all video IDs in a cluster.
    
    Args:
        cluster_id: Cluster identifier.
        
    Returns:
        List of video IDs.
    """
    cluster_key = f"cluster:{cluster_id}"
    entry = _REGISTRY.get(cluster_key, {})
    return entry.get("videos", [])


def list_videos_by_camera(cluster_id: str, camera_id: str) -> List[str]:
    """
    List all video IDs for a camera.
    
    Args:
        cluster_id: Cluster identifier.
        camera_id: Camera identifier.
        
    Returns:
        List of video IDs.
    """
    camera_key = f"camera:{cluster_id}:{camera_id}"
    entry = _REGISTRY.get(camera_key, {})
    return entry.get("videos", [])


def find_video_by_path(video_path: str) -> Optional[Dict[str, Any]]:
    """
    Find video entry by original path.
    
    Args:
        video_path: Video file path.
        
    Returns:
        Registry entry or None.
    """
    normalized = os.path.normpath(video_path)
    for key, entry in _REGISTRY.items():
        if not key.startswith("cluster:") and not key.startswith("camera:"):
            if entry.get("video_path") and os.path.normpath(entry["video_path"]) == normalized:
                return entry
    return None


def video_exists(video_id: str) -> bool:
    """Check if video is registered."""
    return video_id in _REGISTRY and not video_id.startswith("cluster:") and not video_id.startswith("camera:")


def get_all_videos() -> List[Dict[str, Any]]:
    """Get all registered videos."""
    return [
        entry for key, entry in _REGISTRY.items()
        if not key.startswith("cluster:") and not key.startswith("camera:")
    ]


def save_registry_to_file(filepath: str) -> None:
    """Save registry to local JSON file."""
    with open(filepath, "w") as f:
        json.dump(_REGISTRY, f, indent=2)


def load_registry_from_file(filepath: str) -> None:
    """Load registry from local JSON file."""
    global _REGISTRY, _REGISTRY_LOADED
    if os.path.exists(filepath):
        with open(filepath, "r") as f:
            _REGISTRY = json.load(f)
        _REGISTRY_LOADED = True


def clear_registry() -> None:
    """Clear the in-memory registry."""
    global _REGISTRY
    _REGISTRY = {}


def sync_registry_to_living_map() -> Dict[str, int]:
    """
    Sync all registered videos to the LivingMap topology.
    
    Call this at startup to ensure the LivingMap reflects all
    previously registered videos/cameras.
    
    Returns:
        Dict with counts: {"clusters": n, "cameras": m}
    """
    try:
        from ..living_map.topology import LivingMap, CameraNode, CameraStatus
        living_map = LivingMap()
        
        clusters_added = set()
        cameras_added = set()
        
        for video_id, entry in _REGISTRY.items():
            # Skip index entries
            if video_id.startswith("cluster:") or video_id.startswith("camera:"):
                continue
            
            cluster_id = entry.get("cluster_id")
            camera_id = entry.get("camera_id")
            
            if not cluster_id or not camera_id:
                continue
            
            # Ensure cluster exists
            cluster_topology = living_map.ensure_cluster(cluster_id, name=cluster_id)
            clusters_added.add(cluster_id)
            
            # Add camera if not present
            camera_key = f"{cluster_id}:{camera_id}"
            if camera_key not in cameras_added:
                if not cluster_topology.get_camera(camera_id):
                    camera_node = CameraNode(
                        camera_id=camera_id,
                        cluster_id=cluster_id,
                        name=camera_id,
                        status=CameraStatus.ACTIVE,
                    )
                    cluster_topology.add_camera(camera_node)
                cameras_added.add(camera_key)
        
        return {
            "clusters": len(clusters_added),
            "cameras": len(cameras_added),
        }
    except Exception as e:
        return {"clusters": 0, "cameras": 0, "error": str(e)}


__all__ = [
    "generate_video_id",
    "get_blob_prefix",
    "register_video",
    "get_video_entry",
    "list_videos_by_cluster",
    "list_videos_by_camera",
    "find_video_by_path",
    "video_exists",
    "get_all_videos",
    "save_registry_to_file",
    "load_registry_from_file",
    "clear_registry",
    "sync_registry_to_living_map",
]
