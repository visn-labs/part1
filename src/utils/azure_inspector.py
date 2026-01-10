"""
Azure Blob Storage Inspector - Diagnostic utility to explore blob storage.

This module provides functions to inspect and navigate Azure Blob Storage
to diagnose issues with detecting existing data.
"""
from __future__ import annotations

import os
from typing import Any, Dict, List, Optional
from collections import defaultdict

try:
    from azure.storage.blob import BlobServiceClient, ContainerClient
    AzureBlobServiceClient = BlobServiceClient
except ImportError:
    BlobServiceClient = None
    ContainerClient = None
    AzureBlobServiceClient = Any

from ..config import get_settings


class AzureBlobInspector:
    """
    Inspector for Azure Blob Storage to diagnose data detection issues.
    """
    
    def __init__(self):
        """Initialize the inspector with Azure credentials."""
        settings = get_settings()
        self.connection_string = settings.azure_blob_connection_string
        self.container_name = settings.azure_blob_container
        self.folder_prefix = settings.azure_blob_folder_prefix
        
        if not self.connection_string:
            raise RuntimeError("Azure storage connection string not configured")
        
        if BlobServiceClient is None:
            raise RuntimeError("azure-storage-blob package not installed")
        
        self._client: Optional[Any] = None
    
    def _get_client(self) -> Any:
        """Get or create the blob service client."""
        if self._client is None:
            self._client = BlobServiceClient.from_connection_string(self.connection_string)
        return self._client
    
    def test_connection(self) -> Dict[str, Any]:
        """
        Test connection to Azure Blob Storage.
        
        Returns:
            Dict with connection status and details.
        """
        try:
            client = self._get_client()
            account_info = client.get_account_information()
            
            return {
                "status": "success",
                "connection": "established",
                "account_kind": account_info.get("account_kind"),
                "sku_name": account_info.get("sku_name"),
            }
        except Exception as e:
            return {
                "status": "error",
                "connection": "failed",
                "error": str(e),
                "error_type": type(e).__name__,
            }
    
    def list_containers(self) -> List[Dict[str, Any]]:
        """
        List all containers in the storage account.
        
        Returns:
            List of container information.
        """
        try:
            client = self._get_client()
            containers = []
            
            for container in client.list_containers():
                containers.append({
                    "name": container.name,
                    "last_modified": container.last_modified.isoformat() if container.last_modified else None,
                })
            
            return containers
        except Exception as e:
            return [{"error": str(e)}]
    
    def get_container_info(self) -> Dict[str, Any]:
        """
        Get information about the configured container.
        
        Returns:
            Container information.
        """
        try:
            client = self._get_client()
            container_client = client.get_container_client(self.container_name)
            
            # Check if container exists
            exists = container_client.exists()
            
            if not exists:
                return {
                    "status": "not_found",
                    "container": self.container_name,
                    "exists": False,
                }
            
            properties = container_client.get_container_properties()
            
            return {
                "status": "found",
                "container": self.container_name,
                "exists": True,
                "last_modified": properties.last_modified.isoformat() if properties.last_modified else None,
            }
        except Exception as e:
            return {
                "status": "error",
                "container": self.container_name,
                "error": str(e),
            }
    
    def scan_blob_structure(self, max_blobs: int = 1000) -> Dict[str, Any]:
        """
        Scan and analyze the blob storage structure.
        
        Args:
            max_blobs: Maximum number of blobs to scan.
        
        Returns:
            Detailed structure analysis.
        """
        try:
            client = self._get_client()
            container_client = client.get_container_client(self.container_name)
            
            if not container_client.exists():
                return {
                    "status": "error",
                    "message": f"Container '{self.container_name}' does not exist",
                }
            
            # Scan blobs
            blob_list = list(container_client.list_blobs(name_starts_with=self.folder_prefix))[:max_blobs]
            
            # Organize by structure
            clusters = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
            all_paths = []
            
            for blob in blob_list:
                all_paths.append(blob.name)
                
                # Parse path structure: <prefix>/<cluster>/<camera>/<video_id>/keyframes/<filename>
                parts = blob.name.split('/')
                
                if len(parts) >= 3:
                    # Try to identify cluster and camera
                    if self.folder_prefix and parts[0] == self.folder_prefix.strip('/'):
                        # Path starts with prefix
                        if len(parts) >= 5:
                            cluster_id = parts[1]
                            camera_id = parts[2]
                            video_id = parts[3]
                            
                            clusters[cluster_id][camera_id][video_id].append({
                                "name": blob.name,
                                "size": blob.size,
                                "last_modified": blob.last_modified.isoformat() if blob.last_modified else None,
                            })
                    else:
                        # Try direct parsing
                        cluster_id = parts[0]
                        if len(parts) >= 4:
                            camera_id = parts[1]
                            video_id = parts[2]
                            
                            clusters[cluster_id][camera_id][video_id].append({
                                "name": blob.name,
                                "size": blob.size,
                                "last_modified": blob.last_modified.isoformat() if blob.last_modified else None,
                            })
            
            # Build summary
            cluster_summary = {}
            for cluster_id, cameras in clusters.items():
                cluster_summary[cluster_id] = {
                    "camera_count": len(cameras),
                    "cameras": {},
                }
                
                for camera_id, videos in cameras.items():
                    cluster_summary[cluster_id]["cameras"][camera_id] = {
                        "video_count": len(videos),
                        "videos": list(videos.keys()),
                        "total_files": sum(len(files) for files in videos.values()),
                    }
            
            return {
                "status": "success",
                "container": self.container_name,
                "prefix": self.folder_prefix,
                "total_blobs_scanned": len(blob_list),
                "cluster_count": len(clusters),
                "clusters": cluster_summary,
                "sample_paths": all_paths[:20],  # First 20 paths for inspection
            }
            
        except Exception as e:
            return {
                "status": "error",
                "error": str(e),
                "error_type": type(e).__name__,
            }
    
    def list_blobs_by_prefix(self, prefix: str, max_results: int = 100) -> List[Dict[str, Any]]:
        """
        List blobs with a specific prefix.
        
        Args:
            prefix: Blob name prefix.
            max_results: Maximum results to return.
        
        Returns:
            List of blob information.
        """
        try:
            client = self._get_client()
            container_client = client.get_container_client(self.container_name)
            
            blobs = []
            for blob in container_client.list_blobs(name_starts_with=prefix):
                blobs.append({
                    "name": blob.name,
                    "size": blob.size,
                    "content_type": blob.content_settings.content_type if blob.content_settings else None,
                    "last_modified": blob.last_modified.isoformat() if blob.last_modified else None,
                })
                
                if len(blobs) >= max_results:
                    break
            
            return blobs
            
        except Exception as e:
            return [{"error": str(e)}]
    
    def get_cluster_videos(self, cluster_id: str) -> Dict[str, Any]:
        """
        Get all videos for a specific cluster.
        
        Args:
            cluster_id: Cluster identifier.
        
        Returns:
            Videos organized by camera.
        """
        try:
            client = self._get_client()
            container_client = client.get_container_client(self.container_name)
            
            # Build prefix for this cluster
            cluster_prefix = f"{self.folder_prefix}/{cluster_id}/".lstrip('/')
            
            blobs = container_client.list_blobs(name_starts_with=cluster_prefix)
            
            cameras = defaultdict(lambda: defaultdict(list))
            
            for blob in blobs:
                # Parse path
                parts = blob.name.split('/')
                
                # Find camera and video indices
                try:
                    cluster_idx = parts.index(cluster_id)
                    if cluster_idx + 2 < len(parts):
                        camera_id = parts[cluster_idx + 1]
                        video_id = parts[cluster_idx + 2]
                        
                        cameras[camera_id][video_id].append({
                            "name": blob.name,
                            "size": blob.size,
                            "last_modified": blob.last_modified.isoformat() if blob.last_modified else None,
                        })
                except (ValueError, IndexError):
                    continue
            
            return {
                "status": "success",
                "cluster_id": cluster_id,
                "camera_count": len(cameras),
                "cameras": {
                    cam: {
                        "video_count": len(videos),
                        "videos": list(videos.keys()),
                    }
                    for cam, videos in cameras.items()
                },
            }
            
        except Exception as e:
            return {
                "status": "error",
                "error": str(e),
            }
    
    def get_full_diagnostic(self) -> Dict[str, Any]:
        """
        Get comprehensive diagnostic information.
        
        Returns:
            Complete diagnostic report.
        """
        return {
            "connection": self.test_connection(),
            "containers": self.list_containers(),
            "target_container": self.get_container_info(),
            "blob_structure": self.scan_blob_structure(),
            "configuration": {
                "container_name": self.container_name,
                "folder_prefix": self.folder_prefix,
            },
        }


def get_inspector() -> AzureBlobInspector:
    """Get a singleton Azure blob inspector instance."""
    return AzureBlobInspector()
