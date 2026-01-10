"""
Centralized configuration management for Insights V2.

Loads settings from environment variables with sensible defaults.
"""
from __future__ import annotations

import os
from functools import lru_cache
from typing import Optional

from pydantic import BaseModel, Field


class Settings(BaseModel):
    """Application settings loaded from environment variables."""
    
    # Azure Blob Storage
    azure_blob_connection_string: Optional[str] = Field(
        default=None,
        description="Azure Storage connection string"
    )
    azure_blob_container: str = Field(
        default="video-keyframes",
        description="Container name for keyframe storage"
    )
    azure_blob_folder_prefix: str = Field(
        default="keyframes",
        description="Folder prefix within container"
    )
    
    # PHI-4 Model Endpoint
    phi4_endpoint: Optional[str] = Field(
        default=None,
        description="PHI-4 multimodal model endpoint URL"
    )
    phi4_api_key: Optional[str] = Field(
        default=None,
        description="API key for PHI-4 endpoint"
    )
    phi4_model_name: str = Field(
        default="Phi-4-multimodal-instruct",
        description="Model name for API calls"
    )
    
    # Grid Stacking Configuration
    default_grid_size: int = Field(
        default=2,
        ge=1,
        le=5,
        description="Default NxN grid size for keyframe stacking"
    )
    max_grid_size: int = Field(
        default=4,
        description="Maximum allowed grid dimension"
    )
    
    # Keyframe Extraction
    output_dir: str = Field(
        default="./output",
        description="Local output directory for processed videos"
    )
    max_keyframes: int = Field(
        default=1000,
        description="Maximum keyframes to extract per video"
    )
    jpeg_quality: int = Field(
        default=95,
        ge=1,
        le=100,
        description="JPEG encoding quality for keyframes (95+ recommended to prevent quality loss)"
    )
    use_png_for_grids: bool = Field(
        default=False,
        description="Use PNG format for grid images (lossless but larger file size)"
    )
    
    # Processing
    enable_progress_bar: bool = Field(
        default=True,
        description="Show progress bar during extraction"
    )
    verbose: bool = Field(
        default=True,
        description="Enable verbose logging"
    )
    
    @classmethod
    def load(cls) -> "Settings":
        """Load settings from environment variables."""
        return cls(
            azure_blob_connection_string=os.getenv("AZURE_STORAGE_CONNECTION_STRING"),
            azure_blob_container=os.getenv("AZURE_BLOB_CONTAINER", "video-keyframes"),
            azure_blob_folder_prefix=os.getenv("AZURE_BLOB_FOLDER_PREFIX", "keyframes"),
            phi4_endpoint=os.getenv("AZURE_PHI_ENDPOINT"),
            phi4_api_key=os.getenv("AZURE_PHI_API_KEY"),
            phi4_model_name=os.getenv("PHI4_MODEL_NAME", "Phi-4-multimodal-instruct"),
            default_grid_size=int(os.getenv("DEFAULT_GRID_SIZE", "2")),
            max_grid_size=int(os.getenv("MAX_GRID_SIZE", "4")),
            output_dir=os.getenv("OUTPUT_DIR", "./output"),
            max_keyframes=int(os.getenv("MAX_KEYFRAMES", "1000")),
            jpeg_quality=int(os.getenv("JPEG_QUALITY", "90")),
            enable_progress_bar=os.getenv("ENABLE_PROGRESS_BAR", "true").lower() == "true",
            verbose=os.getenv("VERBOSE", "true").lower() == "true",
        )


@lru_cache()
def get_settings() -> Settings:
    """Get cached settings instance."""
    return Settings.load()


# Default calibration for scoring
DEFAULT_CALIBRATION = 0.0001

__all__ = ["Settings", "get_settings", "DEFAULT_CALIBRATION"]
