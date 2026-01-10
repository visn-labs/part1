"""
Azure Bootstrap - Automatically sync video registry with Azure Blob Storage.

This module scans Azure on startup and populates the video registry
with all existing videos, ensuring the system can access previously
uploaded data.
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Set
from collections import defaultdict

try:
    from azure.storage.blob import BlobServiceClient
except ImportError:
    BlobServiceClient = None

from ..config import get_settings
from .video_registry import register_video


def parse_blob_path(blob_name: str, prefix: str) -> Optional[Dict[str, str]]:
    """
    Parse blob path to extract cluster, camera, video_id.
    
    Expected format: <prefix>/<cluster>/<camera>/<video_id>/keyframes/<filename>
    
    Args:
        blob_name: Full blob path
        prefix: Configured prefix
    
    Returns:
        Dict with cluster_id, camera_id, video_id, filename or None
    """
    # Remove prefix if present
    path = blob_name
    if prefix and blob_name.startswith(prefix):
        path = blob_name[len(prefix):].lstrip('/')
    
    parts = path.split('/')
    
    # Expected: <cluster>/<camera>/<video_id>/keyframes/<filename>
    if len(parts) >= 5 and parts[-2] == 'keyframes':
        return {
            'cluster_id': parts[0],
            'camera_id': parts[1],
            'video_id': parts[2],
            'filename': parts[-1],
        }
    
    # Try alternate format: <cluster>/<camera>/keyframes/<filename>
    if len(parts) >= 4 and parts[-2] == 'keyframes':
        # Video ID might be missing - use cluster_camera as video_id
        video_id = f"{parts[0]}_{parts[1]}_unknown"
        return {
            'cluster_id': parts[0],
            'camera_id': parts[1],
            'video_id': video_id,
            'filename': parts[-1],
        }
    
    return None


def bootstrap_from_azure() -> Dict[str, Any]:
    """
    Scan Azure Blob Storage and populate the video registry.
    
    This should be called on application startup to ensure
    previously uploaded videos are available.
    
    Returns:
        Dict with bootstrap results and statistics.
    """
    if BlobServiceClient is None:
        return {
            "status": "error",
            "message": "azure-storage-blob package not installed",
        }
    
    settings = get_settings()
    connection_string = settings.azure_blob_connection_string
    container_name = settings.azure_blob_container
    prefix = settings.azure_blob_folder_prefix
    
    if not connection_string:
        return {
            "status": "error",
            "message": "Azure connection string not configured",
        }
    
    try:
        client = BlobServiceClient.from_connection_string(connection_string)
        container_client = client.get_container_client(container_name)
        
        if not container_client.exists():
            return {
                "status": "error",
                "message": f"Container '{container_name}' does not exist",
            }
        
        # Scan all blobs
        blobs = container_client.list_blobs(name_starts_with=prefix)
        
        # Organize by video
        videos = defaultdict(lambda: {
            'cluster_id': None,
            'camera_id': None,
            'video_id': None,
            'keyframes': [],
            'blob_paths': set(),
        })
        
        processed_count = 0
        skipped_count = 0
        
        for blob in blobs:
            parsed = parse_blob_path(blob.name, prefix)
            
            if not parsed:
                skipped_count += 1
                continue
            
            video_id = parsed['video_id']
            
            # Initialize video entry
            if videos[video_id]['video_id'] is None:
                videos[video_id]['cluster_id'] = parsed['cluster_id']
                videos[video_id]['camera_id'] = parsed['camera_id']
                videos[video_id]['video_id'] = video_id
            
            # Add keyframe
            videos[video_id]['keyframes'].append(parsed['filename'])
            videos[video_id]['blob_paths'].add(blob.name)
            processed_count += 1
        
        # Register each video in the registry
        registered_count = 0
        for video_id, video_data in videos.items():
            try:
                # Register video in the registry
                register_video(
                    video_id=video_id,
                    video_path=f"azure://{container_name}/{video_id}",  # Virtual path
                    cluster_id=video_data['cluster_id'],
                    camera_id=video_data['camera_id'],
                    keyframe_count=len(video_data['keyframes']),
                    metadata={
                        'source': 'azure_bootstrap',
                        'blob_prefix': prefix,
                        'sample_paths': list(video_data['blob_paths'])[:5],
                    }
                )
                registered_count += 1
            except Exception as e:
                print(f"Warning: Failed to register video {video_id}: {e}")
        
        return {
            "status": "success",
            "blobs_processed": processed_count,
            "blobs_skipped": skipped_count,
            "videos_found": len(videos),
            "videos_registered": registered_count,
            "clusters": list(set(v['cluster_id'] for v in videos.values() if v['cluster_id'])),
            "video_ids": list(videos.keys())[:20],  # First 20
        }
        
    except Exception as e:
        return {
            "status": "error",
            "message": str(e),
            "error_type": type(e).__name__,
        }


def sync_azure_to_registry() -> Dict[str, Any]:
    """
    Alias for bootstrap_from_azure for backward compatibility.
    """
    return bootstrap_from_azure()


def check_azure_connection() -> Dict[str, Any]:
    """
    Check Azure Blob Storage connection and return status.
    
    Returns:
        Dict with connection status and details.
    """
    settings = get_settings()
    
    if not BlobServiceClient:
        return {
            "connected": False,
            "message": "Azure SDK not installed (azure-storage-blob)",
        }
    
    connection_string = settings.azure_blob_connection_string
    if not connection_string:
        return {
            "connected": False,
            "message": "Azure connection string not configured (AZURE_BLOB_CONNECTION_STRING)",
        }
    
    container_name = settings.azure_blob_container
    
    try:
        blob_service = BlobServiceClient.from_connection_string(connection_string)
        container_client = blob_service.get_container_client(container_name)
        
        # Try to list blobs (limit to 1 for speed)
        blobs = list(container_client.list_blobs(results_per_page=1))
        
        return {
            "connected": True,
            "container": container_name,
            "message": "Successfully connected to Azure Blob Storage",
            "blob_count": "available",
        }
        
    except Exception as e:
        return {
            "connected": False,
            "message": f"Failed to connect: {str(e)}",
            "error_type": type(e).__name__,
        }
