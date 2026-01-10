"""
Prompt templates for Insights V2.

Contains all prompt templates for video analysis including grid-aware prompts
for the PHI-4 multimodal model.
"""
from .templates import (
    # Grid-aware prompts
    SYSTEM_SUMMARY_GRID,
    SYSTEM_REASONING_GRID,
    SYSTEM_METADATA_GRID,
    GRID_LAYOUT_TEMPLATE,
    # Legacy prompts
    SYSTEM_SUMMARY,
    SYSTEM_REASONING,
    CAMERA_METADATA_SCHEMA,
    CAMERA_METADATA_PROMPT,
    CLUSTER_SCHEMA,
    CLUSTER_PROMPT,
    # Builders
    build_summary_prompt,
    build_reasoning_prompt,
    build_camera_metadata_prompt,
    build_cluster_metadata_prompt,
    build_grid_context_prompt,
)

__all__ = [
    "SYSTEM_SUMMARY_GRID",
    "SYSTEM_REASONING_GRID",
    "SYSTEM_METADATA_GRID",
    "GRID_LAYOUT_TEMPLATE",
    "SYSTEM_SUMMARY",
    "SYSTEM_REASONING",
    "CAMERA_METADATA_SCHEMA",
    "CAMERA_METADATA_PROMPT",
    "CLUSTER_SCHEMA",
    "CLUSTER_PROMPT",
    "build_summary_prompt",
    "build_reasoning_prompt",
    "build_camera_metadata_prompt",
    "build_cluster_metadata_prompt",
    "build_grid_context_prompt",
]
