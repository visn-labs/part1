"""
Azure Blob Storage module for Insights V2.

Provides upload and retrieval functionality for keyframes and metadata.
"""
from .client import AzureBlobClient, BaseKeyframeStorage
from .uploader import (
    upload_keyframe_images,
    upload_keyframe_bundle,
    flush_cluster,
    flush_camera,
    delete_keyframe_assets,
)
from .video_registry import (
    generate_video_id,
    get_blob_prefix,
    register_video,
    get_video_entry,
    list_videos_by_cluster,
    list_videos_by_camera,
    find_video_by_path,
    video_exists,
)
from .retrieval import (
    KeyframeRetrievalService,
    get_retrieval_service,
)

__all__ = [
    # Client
    "AzureBlobClient",
    "BaseKeyframeStorage",
    # Uploader
    "upload_keyframe_images",
    "upload_keyframe_bundle",
    "flush_cluster",
    "flush_camera",
    "delete_keyframe_assets",
    # Video Registry
    "generate_video_id",
    "get_blob_prefix",
    "register_video",
    "get_video_entry",
    "list_videos_by_cluster",
    "list_videos_by_camera",
    "find_video_by_path",
    "video_exists",
    # Retrieval Service
    "KeyframeRetrievalService",
    "get_retrieval_service",
]
