"""
Living Map module for spatial awareness and camera topology.

Implements the "Living Map" data structure that represents:
- Cluster topology with camera nodes
- Weighted edges representing travel times between cameras
- Memory slots for cluster pulse summaries
"""
from .topology import (
    CameraNode,
    CameraEdge,
    ClusterTopology,
    LivingMap,
    get_living_map,
)
from .traversal import (
    PathFinder,
    SpatialQuery,
    NeighborResult,
)

__all__ = [
    "CameraNode",
    "CameraEdge", 
    "ClusterTopology",
    "LivingMap",
    "get_living_map",
    "PathFinder",
    "SpatialQuery",
    "NeighborResult",
]
