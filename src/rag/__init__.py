"""
RAG (Retrieval-Augmented Generation) pipeline for Insights V2.

Provides grid-aware video analysis using PHI-4 multimodal model.
"""
from .pipeline import RagPipeline, GridAwareRagPipeline

__all__ = ["RagPipeline", "GridAwareRagPipeline"]
