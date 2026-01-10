"""
Grid stacking module for Insights V2.

This module provides functionality to create NxN grid stacks of keyframes
for efficient multi-frame analysis by the PHI model. The temporal awareness
is preserved through the grid arrangement.
"""
from .stacker import KeyframeGridStacker, GridStack, create_grid_stacks

__all__ = ["KeyframeGridStacker", "GridStack", "create_grid_stacks"]
