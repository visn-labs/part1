"""
Main entry point for Insights V2 API.

Run with: uvicorn src.main:app --reload
"""
from .api import app

__all__ = ["app"]
