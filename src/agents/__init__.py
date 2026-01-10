"""
Agents module for Insights V2.

Implements the agentic "brain" that orchestrates video analysis:
- Orchestrator Agent: Central router with intricacy evaluation
- Context Scout Agent: Spatiotemporal search space planner
- Visual Reasoning Agent: Grid-based visual analyst
- Summarizer Agent: Context-aware video summarizer
- Cartographer Agent: Living map updater
- Cluster Analyst Agent: Periodic cluster pulse generator
- Keyframe Discovery Agent: Intelligent keyframe selection without explicit IDs
"""
from .orchestrator import (
    OrchestratorAgent,
    IntricacyLevel,
    GridStrategy,
    AnalysisIntent,
)
from .context_scout import (
    ContextScoutAgent,
    SearchWindow,
    SpatiotemporalQuery,
)
from .visual_reasoning import (
    VisualReasoningAgent,
    ReasoningChain,
    VisualEvidence,
)
from .summarizer import (
    SummarizerAgent,
    VideoSummary,
    ContextualSummary,
)
from .cartographer import (
    CartographerAgent,
    MovementObservation,
)
from .cluster_analyst import (
    ClusterAnalystAgent,
    ClusterPulseReport,
)
from .keyframe_discovery import (
    KeyframeDiscoveryAgent,
    KeyframeSearchPlan,
    SearchScope,
    get_discovery_agent,
)

__all__ = [
    # Orchestrator
    "OrchestratorAgent",
    "IntricacyLevel",
    "GridStrategy",
    "AnalysisIntent",
    # Context Scout
    "ContextScoutAgent",
    "SearchWindow",
    "SpatiotemporalQuery",
    # Visual Reasoning
    "VisualReasoningAgent",
    "ReasoningChain",
    "VisualEvidence",
    # Summarizer
    "SummarizerAgent",
    "VideoSummary",
    "ContextualSummary",
    # Cartographer
    "CartographerAgent",
    "MovementObservation",
    # Cluster Analyst
    "ClusterAnalystAgent",
    "ClusterPulseReport",
    # Keyframe Discovery
    "KeyframeDiscoveryAgent",
    "KeyframeSearchPlan",
    "SearchScope",
    "get_discovery_agent",
]
