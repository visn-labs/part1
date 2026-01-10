"""
Azure Blob Storage client for keyframe storage and retrieval.
"""
from __future__ import annotations

import os
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse

import httpx

try:
    from azure.storage.blob import BlobServiceClient
except ImportError:
    BlobServiceClient = None  # type: ignore

from ..config import get_settings


class BaseKeyframeStorage:
    """Base interface for keyframe storage operations."""
    
    async def get_keyframe(self, video_id: str, frame_id: str) -> Optional[bytes]:
        """Retrieve keyframe image data."""
        raise NotImplementedError
    
    async def get_metadata(self, video_id: str, frame_id: str) -> Optional[Dict[str, Any]]:
        """Retrieve keyframe metadata."""
        raise NotImplementedError
    
    async def list_keyframes(self, video_id: str) -> List[Dict[str, Any]]:
        """List all keyframes for a video."""
        raise NotImplementedError
    
    async def get_camera_frames(self, video_id: str) -> List[Dict[str, Any]]:
        """Get all frames for a camera/video."""
        raise NotImplementedError


class AzureBlobClient(BaseKeyframeStorage):
    """
    Azure Blob Storage client for keyframe operations.
    
    Provides async methods for uploading and retrieving keyframes
    from Azure Blob Storage.
    """
    
    def __init__(
        self,
        connection_string: Optional[str] = None,
        container_name: Optional[str] = None,
        folder_prefix: str = "keyframes",
    ):
        """
        Initialize the Azure Blob client.
        
        Args:
            connection_string: Azure Storage connection string.
            container_name: Container name for keyframes.
            folder_prefix: Folder prefix within container.
        """
        settings = get_settings()
        self.connection_string = connection_string or settings.azure_blob_connection_string
        self.container_name = container_name or settings.azure_blob_container
        self.folder_prefix = folder_prefix or settings.azure_blob_folder_prefix
        
        self._client: Optional[BlobServiceClient] = None
        self._metadata_cache: Dict[str, Dict[str, Any]] = {}
    
    def _get_client(self) -> BlobServiceClient:
        """Get or create the blob service client."""
        if self._client is None:
            if not self.connection_string:
                raise RuntimeError(
                    "Azure storage connection string not configured. "
                    "Set AZURE_STORAGE_CONNECTION_STRING environment variable."
                )
            if BlobServiceClient is None:
                raise RuntimeError(
                    "azure-storage-blob package not installed. "
                    "Run: pip install azure-storage-blob"
                )
            self._client = BlobServiceClient.from_connection_string(self.connection_string)
        return self._client
    
    def _build_blob_path(
        self,
        cluster_id: str,
        camera_id: str,
        video_id: str,
        frame_id: str,
        extension: str = ".jpg",
    ) -> str:
        """Build the blob path for a keyframe."""
        # Structure: <prefix>/<cluster>/<camera>/<video_id>/keyframes/<frame_id>.jpg
        parts = [self.folder_prefix, cluster_id, camera_id, video_id, "keyframes", f"{frame_id}{extension}"]
        return "/".join(p.strip("/") for p in parts if p)
    
    async def get_keyframe(self, video_id: str, frame_id: str) -> Optional[bytes]:
        """
        Retrieve keyframe image data.
        
        Args:
            video_id: Video/camera identifier.
            frame_id: Frame identifier.
            
        Returns:
            Image bytes or None if not found.
        """
        try:
            client = self._get_client()
            container = client.get_container_client(self.container_name)
            
            # Check if we have a cached prefix for this video
            cached_prefix = self._metadata_cache.get(f"prefix:{video_id}")
            
            # Build path patterns to try
            patterns = []
            
            if cached_prefix:
                # Use cached prefix first
                patterns.append(f"{cached_prefix}{frame_id}.jpg")
            
            # Extract potential cluster/camera from video_id
            parts = video_id.split('_')
            if len(parts) >= 3:
                # Try cluster_camera_hash format
                for i in range(1, len(parts)):
                    cluster = '_'.join(parts[:i])
                    camera = '_'.join(parts[i:-1]) if i < len(parts) - 1 else parts[i]
                    patterns.append(f"{self.folder_prefix}/{cluster}/{camera}/{video_id}/keyframes/{frame_id}.jpg")
            
            # Common fallback patterns
            patterns.extend([
                f"{self.folder_prefix}/{video_id}/keyframes/{frame_id}.jpg",
                f"{video_id}/keyframes/{frame_id}.jpg",
            ])
            
            # Try each pattern
            for pattern in patterns:
                try:
                    blob = container.get_blob_client(pattern.lstrip('/'))
                    data = blob.download_blob().readall()
                    if data:
                        # Cache the successful pattern prefix
                        prefix = '/'.join(pattern.split('/')[:-1]) + '/'
                        self._metadata_cache[f"prefix:{video_id}"] = prefix
                        return data
                except Exception:
                    continue
            
            return None
        except Exception as e:
            print(f"Error getting keyframe {frame_id} for {video_id}: {e}")
            return None
    
    async def get_metadata(self, video_id: str, frame_id: str) -> Optional[Dict[str, Any]]:
        """
        Retrieve keyframe metadata.
        
        Args:
            video_id: Video/camera identifier.
            frame_id: Frame identifier.
            
        Returns:
            Metadata dict or None if not found.
        """
        cache_key = f"{video_id}/{frame_id}"
        if cache_key in self._metadata_cache:
            return self._metadata_cache[cache_key]
        
        # For now, return minimal metadata
        # Full implementation would fetch from metadata store
        return {"id": frame_id, "video_id": video_id}
    
    async def list_keyframes(
        self,
        video_id: str,
        cluster_id: Optional[str] = None,
        camera_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        List all keyframes for a video.
        
        Args:
            video_id: Video identifier.
            cluster_id: Optional cluster ID for path construction.
            camera_id: Optional camera ID for path construction.
            
        Returns:
            List of keyframe metadata dicts.
        """
        try:
            client = self._get_client()
            container = client.get_container_client(self.container_name)
            
            # Try multiple path patterns for compatibility
            prefixes_to_try = []
            
            # Pattern 1: <prefix>/<cluster>/<camera>/<video_id>/keyframes/
            if cluster_id and camera_id:
                pattern1 = f"{self.folder_prefix}/{cluster_id}/{camera_id}/{video_id}/keyframes/"
                prefixes_to_try.append(pattern1.lstrip('/'))
            
            # Pattern 2: Extract cluster/camera from video_id format: cluster_camera_hash
            # Example: sample_cluster_sample_camera_4dcac9411277fcd3
            parts = video_id.split('_')
            if len(parts) >= 3:
                # Try to find cluster and camera in the video_id
                # Common format: <cluster>_<camera>_<hash>
                for i in range(1, len(parts)):
                    potential_cluster = '_'.join(parts[:i])
                    potential_camera = '_'.join(parts[i:-1]) if i < len(parts) - 1 else parts[i]
                    
                    pattern = f"{self.folder_prefix}/{potential_cluster}/{potential_camera}/{video_id}/keyframes/"
                    prefixes_to_try.append(pattern.lstrip('/'))
            
            # Pattern 3: <prefix>/<cluster>/<camera>/keyframes/ (old format)
            if cluster_id and camera_id:
                pattern3 = f"{self.folder_prefix}/{cluster_id}/{camera_id}/keyframes/"
                prefixes_to_try.append(pattern3.lstrip('/'))
            
            # Pattern 4: Direct video_id path
            pattern4 = f"{self.folder_prefix}/{video_id}/keyframes/"
            prefixes_to_try.append(pattern4.lstrip('/'))
            
            results = []
            successful_prefix = None
            
            for prefix in prefixes_to_try:
                try:
                    blobs = list(container.list_blobs(name_starts_with=prefix))
                    if blobs:
                        for blob in blobs:
                            name = os.path.basename(blob.name)
                            frame_id = os.path.splitext(name)[0]
                            results.append({
                                "id": frame_id,
                                "blob_name": blob.name,
                                "size": blob.size,
                                "video_id": video_id,
                                "full_path": blob.name,
                            })
                        successful_prefix = prefix
                        break  # Found keyframes, stop trying
                except Exception as e:
                    continue
            
            # Cache the successful prefix pattern for this video
            if successful_prefix and results:
                self._metadata_cache[f"prefix:{video_id}"] = successful_prefix
            
            return results
        except Exception as e:
            print(f"Error listing keyframes for {video_id}: {e}")
            return []
    
    async def get_camera_frames(self, video_id: str) -> List[Dict[str, Any]]:
        """
        Get all frames for a camera/video.
        
        Args:
            video_id: Video/camera identifier.
            
        Returns:
            List of frame metadata dicts.
        """
        return await self.list_keyframes(video_id)
    
    async def upload_keyframe(
        self,
        video_id: str,
        frame_id: str,
        data: bytes,
        content_type: str = "image/jpeg",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Upload a single keyframe.
        
        Args:
            video_id: Video/camera identifier.
            frame_id: Frame identifier.
            data: Image bytes.
            content_type: MIME type.
            metadata: Optional metadata dict.
            
        Returns:
            Upload result dict.
        """
        from azure.storage.blob import ContentSettings
        
        client = self._get_client()
        container = client.get_container_client(self.container_name)
        
        # Ensure container exists
        try:
            container.create_container()
        except Exception:
            pass
        
        blob_path = f"{self.folder_prefix}/{video_id}/keyframes/{frame_id}.jpg"
        
        container.upload_blob(
            name=blob_path,
            data=data,
            overwrite=True,
            content_settings=ContentSettings(content_type=content_type),
        )
        
        return {
            "id": frame_id,
            "blob_name": blob_path,
            "size": len(data),
            "video_id": video_id,
        }
    
    async def download_from_url(self, url: str) -> Optional[bytes]:
        """
        Download image from a URL (e.g., SAS URL).
        
        Args:
            url: URL to download from.
            
        Returns:
            Image bytes or None on failure.
        """
        try:
            async with httpx.AsyncClient(timeout=60) as client:
                resp = await client.get(url)
                resp.raise_for_status()
                return resp.content
        except Exception:
            return None


__all__ = ["AzureBlobClient", "BaseKeyframeStorage"]
