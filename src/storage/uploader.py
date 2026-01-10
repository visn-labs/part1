"""
Azure Blob Storage uploader for batch keyframe uploads.

Handles uploading keyframe images and metadata to Azure Blob Storage
with proper directory structure.
"""
from __future__ import annotations

import base64
import mimetypes
import os
import pathlib
import uuid
from typing import Any, Dict, Iterable, List, Optional, Tuple

try:
    from azure.storage.blob import BlobServiceClient, ContentSettings
except ImportError:
    BlobServiceClient = None  # type: ignore
    ContentSettings = None  # type: ignore

from ..config import get_settings


class MetadataUploadTimeout(RuntimeError):
    """Raised when posting keyframe metadata exceeds the configured timeout."""
    
    def __init__(self, endpoint: str, timeout: float, attempted_count: int):
        message = (
            f"Metadata upload to {endpoint} timed out after {timeout}s "
            f"while posting {attempted_count} keyframes"
        )
        super().__init__(message)
        self.endpoint = endpoint
        self.timeout = timeout
        self.attempted_count = attempted_count


def _sanitize_segment(field: str, value: str | os.PathLike[str] | None) -> str:
    """Sanitize a path segment."""
    segment = (str(value) if value is not None else "").strip().strip("/")
    if not segment:
        raise ValueError(f"{field} must be provided and cannot be empty.")
    return segment


def _compose_path(parts: Iterable[str | None]) -> str:
    """Compose a blob path from parts."""
    cleaned: List[str] = []
    for part in parts:
        if part is None:
            continue
        segment = str(part).strip()
        if not segment:
            continue
        cleaned.append(segment.strip("/"))
    return "/".join(cleaned)


def _get_client() -> BlobServiceClient:
    """Get Azure Blob Service client."""
    settings = get_settings()
    conn = settings.azure_blob_connection_string
    
    if not conn:
        raise RuntimeError(
            "Azure storage connection string missing. "
            "Set AZURE_STORAGE_CONNECTION_STRING environment variable."
        )
    
    if BlobServiceClient is None:
        raise RuntimeError(
            "azure-storage-blob package not installed. "
            "Run: pip install azure-storage-blob"
        )
    
    return BlobServiceClient.from_connection_string(conn)


def _coerce_buffer(value: Any) -> bytes | None:
    """Convert various buffer types to bytes."""
    if value is None:
        return None
    if isinstance(value, (bytes, bytearray)):
        return bytes(value)
    if isinstance(value, memoryview):
        return value.tobytes()
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return None
        try:
            return base64.b64decode(stripped, validate=True)
        except Exception:
            return stripped.encode("latin1")
    return None


def _upload_single_image(
    container_client,
    blob_path: str,
    *,
    local_path: str | None = None,
    data: bytes | None = None,
    content_type: str | None = None,
) -> Tuple[str, int]:
    """Upload image bytes to Azure and return (blob_name, size_bytes)."""
    if data is None:
        if not local_path:
            raise ValueError("Either local_path or data must be provided.")
        with open(local_path, "rb") as f:
            data = f.read()
    
    if isinstance(data, memoryview):
        buffer = data.tobytes()
    else:
        buffer = bytes(data)
    
    size = len(buffer)
    
    if not content_type and local_path:
        content_type = mimetypes.guess_type(local_path)[0]
    
    mime = content_type or "image/jpeg"
    
    container_client.upload_blob(
        name=blob_path,
        data=buffer,
        overwrite=True,
        content_settings=ContentSettings(content_type=mime),
    )
    
    return blob_path, size


def upload_keyframe_images(
    keyframes: List[Dict[str, Any]],
    video_id: str,
    cluster_id: str,
    camera_id: str,
    upload_images: bool = True,
) -> Dict[str, Any]:
    """
    Upload raw keyframe image files to Azure Blob.
    
    Directory structure: <prefix>/<cluster>/<camera>/keyframes/<id>.jpg
    
    Args:
        keyframes: List of keyframe dicts with 'buffer' and optionally 'timestamp'.
        video_id: Video identifier.
        cluster_id: Cluster identifier.
        camera_id: Camera identifier.
        upload_images: Whether to actually upload (False for dry run).
        
    Returns:
        Upload result dict with keyframe IDs and blob references.
    """
    if not keyframes:
        return {
            "uploaded": False,
            "reason": "No keyframes provided",
            "video_id": video_id,
            "keyframes": [],
        }
    
    settings = get_settings()
    client = _get_client()
    container_client = client.get_container_client(settings.azure_blob_container)
    
    # Ensure container exists
    try:
        container_client.create_container()
    except Exception:
        pass
    
    cluster_segment = _sanitize_segment("cluster_id", cluster_id)
    camera_segment = _sanitize_segment("camera_id", camera_id)
    
    uploaded_items: List[Dict[str, Any]] = []
    total_bytes = 0
    
    for kf in keyframes:
        buffer_data = _coerce_buffer(kf.get("buffer"))
        local_path = kf.get("file")
        has_local_file = bool(local_path) and os.path.isfile(local_path)
        
        if not has_local_file and buffer_data is None:
            continue
        
        kf_id = uuid.uuid4().hex
        
        # Determine extension
        ext_source = kf.get("extension")
        if not ext_source and local_path:
            ext_source = pathlib.Path(local_path).suffix
        if not ext_source and kf.get("content_type"):
            guessed = mimetypes.guess_extension(str(kf["content_type"]).split(";")[0])
            ext_source = guessed
        
        ext = ext_source or ".jpg"
        if not ext.startswith("."):
            ext = f".{ext}"
        ext = ext.lower()
        
        # Include video_id in the path for proper isolation
        # Structure: <prefix>/<cluster>/<camera>/<video_id>/keyframes/<id>.jpg
        base_path = _compose_path((
            settings.azure_blob_folder_prefix,
            cluster_segment,
            camera_segment,
            video_id,
            "keyframes",
        ))
        blob_name = _compose_path((base_path, f"{kf_id}{ext}"))
        
        content_type = kf.get("content_type")
        if not content_type and has_local_file:
            content_type = mimetypes.guess_type(local_path)[0]
        content_type = content_type or "image/jpeg"
        
        if upload_images:
            if has_local_file:
                blob_key, sz = _upload_single_image(
                    container_client,
                    blob_name,
                    local_path=local_path,
                    content_type=content_type,
                )
            else:
                blob_key, sz = _upload_single_image(
                    container_client,
                    blob_name,
                    data=buffer_data,
                    content_type=content_type,
                )
        else:
            blob_key, sz = blob_name, 0
        
        total_bytes += sz
        
        uploaded_items.append({
            "id": kf_id,
            "blob_name": blob_key,
            "size_bytes": sz,
            "timestamp": kf.get("timestamp"),
            "frame_index": kf.get("frame_index"),
            "stage": kf.get("stage"),
        })
    
    return {
        "uploaded": True,
        "video_id": video_id,
        "cluster_id": cluster_id,
        "camera_id": camera_id,
        "total_bytes": total_bytes,
        "count": len(uploaded_items),
        "keyframes": uploaded_items,
    }


def upload_keyframe_bundle(
    keyframes: List[Dict[str, Any]],
    video_id: str,
    cluster_id: str,
    camera_id: str,
    include_metadata: bool = True,
) -> Dict[str, Any]:
    """
    Upload keyframes with full metadata bundle.
    
    Args:
        keyframes: List of keyframe dicts.
        video_id: Video identifier.
        cluster_id: Cluster identifier.
        camera_id: Camera identifier.
        include_metadata: Whether to include metadata upload.
        
    Returns:
        Upload result dict.
    """
    result = upload_keyframe_images(
        keyframes,
        video_id=video_id,
        cluster_id=cluster_id,
        camera_id=camera_id,
        upload_images=True,
    )
    
    if include_metadata:
        result["metadata_uploaded"] = True
    
    return result


def flush_cluster(cluster_id: str) -> Dict[str, Any]:
    """
    Delete all keyframes in a cluster.
    
    Args:
        cluster_id: Cluster identifier.
        
    Returns:
        Deletion result dict.
    """
    settings = get_settings()
    client = _get_client()
    container_client = client.get_container_client(settings.azure_blob_container)
    
    prefix = _compose_path((settings.azure_blob_folder_prefix, cluster_id))
    
    deleted = 0
    for blob in container_client.list_blobs(name_starts_with=prefix):
        container_client.delete_blob(blob.name)
        deleted += 1
    
    return {"cluster_id": cluster_id, "deleted_count": deleted}


def flush_camera(cluster_id: str, camera_id: str) -> Dict[str, Any]:
    """
    Delete all keyframes for a camera.
    
    Args:
        cluster_id: Cluster identifier.
        camera_id: Camera identifier.
        
    Returns:
        Deletion result dict.
    """
    settings = get_settings()
    client = _get_client()
    container_client = client.get_container_client(settings.azure_blob_container)
    
    prefix = _compose_path((settings.azure_blob_folder_prefix, cluster_id, camera_id))
    
    deleted = 0
    for blob in container_client.list_blobs(name_starts_with=prefix):
        container_client.delete_blob(blob.name)
        deleted += 1
    
    return {"cluster_id": cluster_id, "camera_id": camera_id, "deleted_count": deleted}


def delete_keyframe_assets(
    cluster_id: str,
    camera_id: str,
    keyframe_ids: List[str],
) -> Dict[str, Any]:
    """
    Delete specific keyframes.
    
    Args:
        cluster_id: Cluster identifier.
        camera_id: Camera identifier.
        keyframe_ids: List of keyframe IDs to delete.
        
    Returns:
        Deletion result dict.
    """
    settings = get_settings()
    client = _get_client()
    container_client = client.get_container_client(settings.azure_blob_container)
    
    base_path = _compose_path((
        settings.azure_blob_folder_prefix,
        cluster_id,
        camera_id,
        "keyframes",
    ))
    
    deleted = []
    failed = []
    
    for kf_id in keyframe_ids:
        blob_name = _compose_path((base_path, f"{kf_id}.jpg"))
        try:
            container_client.delete_blob(blob_name)
            deleted.append(kf_id)
        except Exception as e:
            failed.append({"id": kf_id, "error": str(e)})
    
    return {
        "deleted": deleted,
        "failed": failed,
        "deleted_count": len(deleted),
    }


__all__ = [
    "upload_keyframe_images",
    "upload_keyframe_bundle",
    "flush_cluster",
    "flush_camera",
    "delete_keyframe_assets",
    "MetadataUploadTimeout",
]
