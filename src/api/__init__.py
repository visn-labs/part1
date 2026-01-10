"""
API module for Insights V2.

FastAPI application with endpoints for video processing and analysis.
"""
from .app import app, create_app

__all__ = ["app", "create_app"]
