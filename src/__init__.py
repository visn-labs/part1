"""
Insights V2 - Unified Video Analysis Pipeline

A comprehensive video analysis system that:
1. Extracts keyframes from video using hybrid motion/texture detection
2. Creates temporal-aware grid stacks for efficient multi-frame analysis
3. Uploads to Azure Blob Storage with organized directory structure
4. Provides RAG-based video summarization, reasoning, and metadata generation

Main Endpoints:
- /video/process - Upload and process video
- /video/{video_id}/summarize - Summarize video content
- /video/{video_id}/reason - Answer questions about video
- /video/{video_id}/metadata - Generate cluster metadata
"""

__version__ = "2.0.0"
__all__ = ["__version__"]
