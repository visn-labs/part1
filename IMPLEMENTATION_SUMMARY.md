# Insights V2 - Implementation Summary

## Overview

This document summarizes the comprehensive implementation of the Insights V2 agentic video analysis system, transforming it from a stateless API to a persistent, state-aware architecture with spatial reasoning capabilities.

## Architecture Overview

```
┌─────────────────────────────────────────────────────────────────┐
│                        FastAPI Application                       │
├─────────────────────────────────────────────────────────────────┤
│  Session Router (NEW)    │  Video Router  │  Analysis Router    │
│  - /session              │  - /video      │  - /video/{id}/...  │
│  - /analyze              │                │                     │
│  - /track                │                │                     │
│  - /cluster/{id}/pulse   │                │                     │
└─────────────────────────────────────────────────────────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────────────┐
│                        Agent Layer (NEW)                         │
├─────────────────────────────────────────────────────────────────┤
│  Orchestrator   │ Context Scout │ Visual      │ Summarizer      │
│  - Intent parse │ - Map lookup  │ Reasoning   │ - Context inject│
│  - Strategy     │ - Travel time │ - Recursive │ - Cluster pulse │
│  - Grid calc    │ - Search plan │ - Evidence  │ - Anomaly detect│
├─────────────────┴───────────────┴─────────────┴─────────────────┤
│  Cartographer              │  Cluster Analyst                    │
│  - Learn edges             │  - Periodic pulse                   │
│  - Update travel times     │  - Pattern detection                │
└─────────────────────────────────────────────────────────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────────────┐
│                      State Layer (NEW)                           │
├─────────────────────────────────────────────────────────────────┤
│  SessionManager        │  GlobalState (Singleton)                │
│  - Per-user sessions   │  - Visual Memory                        │
│  - Conversation hist.  │  - Cluster Pulses                       │
│  - Tracked entities    │  - Active Processes                     │
├────────────────────────┴────────────────────────────────────────┤
│  Living Map (Singleton)                                          │
│  - ClusterTopology per cluster                                   │
│  - CameraNode attributes (location, type, FOV)                   │
│  - CameraEdge weights (travel time, confidence)                  │
└─────────────────────────────────────────────────────────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────────────┐
│                      Processing Layer                            │
├─────────────────────────────────────────────────────────────────┤
│  Grid Stacker (ENHANCED)        │  RAG Pipeline                  │
│  - Burned-in metadata           │  - PHI-4 integration           │
│  - Frame ID overlay (F01, F02)  │  - Multi-grid processing       │
│  - Timestamp overlay            │  - Temporal-aware prompts      │
│  - Camera name overlay          │                                │
└─────────────────────────────────────────────────────────────────┘
```

## Implemented Components

### Phase 1: Architectural Foundation

#### State Management (`src/state/`)
- **session.py**: `SessionState`, `SessionManager` - Per-user session tracking with conversation history, visual memory, tracked entities
- **memory.py**: `VisualMemory`, `VisualMemoryEntry`, `ConversationHistory`, `ShortTermMemory` - Multi-indexed memory for visual observations
- **global_state.py**: `GlobalState` (singleton), `ClusterPulse` - Application-wide state with cluster activity summaries

#### Living Map (`src/living_map/`)
- **topology.py**: `CameraNode`, `CameraEdge`, `ClusterTopology`, `LivingMap` - Graph-based camera network with travel time edges
- **traversal.py**: `PathFinder`, `SpatialQuery`, `NeighborResult` - Dijkstra-based path finding and spatial queries

### Phase 2: Agentic Brain

#### Agents (`src/agents/`)
- **orchestrator.py**: `OrchestratorAgent`, `IntricacyLevel`, `GridStrategy`, `AnalysisIntent`
  - Intent parsing from natural language
  - Intricacy evaluation (LOW/MEDIUM/HIGH)
  - Grid strategy calculation
  - "Max 5 Grids" rule enforcement
  
- **keyframe_discovery.py**: `KeyframeDiscoveryAgent`, `SearchScope`, `DiscoveryResult`
  - Intelligent query analysis for automatic keyframe retrieval
  - Location and time reference extraction
  - Search scope determination (SPECIFIC_VIDEO, SPECIFIC_CAMERA, CLUSTER_WIDE, GLOBAL)
  - Video registry consultation for data availability
  
- **context_scout.py**: `ContextScoutAgent`, `SearchWindow`, `SpatiotemporalQuery`
  - Spatiotemporal search planning
  - Travel time-based camera selection
  - Search window optimization

### Phase 3: Visual Processing

#### Grid Stacker Enhancement (`src/grid_stacker/stacker.py`)
- **BurnInConfig**: Configuration for metadata overlay
- **Burned-in metadata**: Frame ID, timestamp, camera name visible in pixels
- **Dynamic font sizing**: Scales with frame dimensions
- **Semi-transparent background**: Readable overlay

#### Payload Optimizer (`src/utils/payload_optimizer.py`)
- **MAX_IMAGES_PER_REQUEST**: Hard limit of 5 images (PHI-4 API constraint)
- **3-Stage Optimization**:
  1. Quality reduction (100 to 75)
  2. Downscaling (50% reduction)
  3. Count reduction (limit grid count)
- **Payload size management**: 10 MB max, 8 MB target
- **Automatic application**: Integrated in all RAG analysis methods

#### Reasoning Advisor (`src/rag/reasoning_advisor.py`)
- **ReasoningAdvisor**: PHI-4 reasoning model integration
- **Dynamic parameter selection**: Analyzes queries to determine optimal grid_size, max_grids, downscale_factor
- **Fallback strategy**: Rule-based parameter selection when reasoning API unavailable
- **Status**: Created but not yet integrated into orchestrator workflow (uses fallback by default)

#### Visual Reasoning (`src/agents/visual_reasoning.py`)
- `VisualReasoningAgent`, `ReasoningChain`, `VisualEvidence`
- Recursive state management for multi-grid analysis
- Evidence chain tracking
- Modes: SINGLE_PASS, RECURSIVE, TRACKING

#### Summarizer (`src/agents/summarizer.py`)
- `SummarizerAgent`, `VideoSummary`, `ContextualSummary`
- Context injection (cluster pulse, time of day)
- Summary types: NARRATIVE, STRUCTURED, TIMELINE, ACTIVITY, SECURITY
- Anomaly detection vs baseline

### Phase 4: Feedback Loop

#### Cartographer (`src/agents/cartographer.py`)
- `CartographerAgent`, `MovementObservation`
- Learning camera relationships from tracking
- Travel time updates via exponential moving average
- Edge confidence decay for stale data

#### Cluster Analyst (`src/agents/cluster_analyst.py`)
- `ClusterAnalystAgent`, `ClusterPulseReport`
- Periodic activity analysis
- Pattern and anomaly detection
- Baseline learning

### Phase 5: User Workflow

#### Session Router (`src/api/routers/session.py`)
- `POST /session` - Create session
- `GET /session/status` - Session status
- `POST /session/location` - Set location context
- `POST /analyze` - Intelligent analysis endpoint
- `POST /track` - Object tracking search planning
- `GET /cluster/{id}/pulse` - Cluster activity pulse
- `GET /cluster/{id}/overview` - Spatial topology

## Key Features

### 1. Burned-In Metadata
Each grid cell displays:
- **Frame ID**: F01, F02, etc. (visible to PHI model)
- **Timestamp**: HH:MM:SS.mmm format
- **Camera Name**: Optional identifier

### 2. Intricacy-Based Strategy
| Intricacy | Grid Size | Use Case |
|-----------|-----------|----------|
| LOW | 2×2 | Quick overview, broad summary |
| MEDIUM | 3×3 | Balanced detail |
| HIGH | 4×4 | Fine-grained analysis, counting |

### 3. Living Map Learning
- Travel times learned from successful tracking
- Exponential moving average for stability
- Confidence decay for stale edges
- Bidirectional edges by default

### 4. Session State
- Conversation history with compression
- Visual memory indexed by cluster, camera, entity, token
- Tracked entities across queries
- Location context (active cluster/camera)

### 5. Cluster Pulse
- Activity level: very_low → very_high
- Peak/quiet time identification
- Pattern detection
- Anomaly detection vs baseline

## API Usage Examples

### Create Session and Analyze
```bash
# Create session
curl -X POST http://localhost:8000/session

# Analyze with session
curl -X POST http://localhost:8000/analyze \
  -H "X-Session-ID: sess_..." \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "How many people walked through the entrance?",
    "video_id": "vid_123",
    "cluster_id": "cluster_A",
    "camera_id": "cam_entrance"
  }'
```

### Track Object
```bash
curl -X POST http://localhost:8000/track \
  -H "X-Session-ID: sess_..." \
  -H "Content-Type: application/json" \
  -d '{
    "entity_description": "person in red jacket",
    "origin_camera": "cam_lobby",
    "origin_time": "2024-01-15T10:30:00",
    "cluster_id": "cluster_A",
    "direction": "forward"
  }'
```

### Get Cluster Pulse
```bash
curl http://localhost:8000/cluster/cluster_A/pulse?period_hours=2
```

## File Structure

```
insights_v2/src/
├── agents/
│   ├── __init__.py
│   ├── orchestrator.py      # Central routing & strategy
│   ├── context_scout.py     # Spatiotemporal planning
│   ├── visual_reasoning.py  # Grid analysis
│   ├── summarizer.py        # Context-aware summaries
│   ├── cartographer.py      # Map learning
│   └── cluster_analyst.py   # Activity analysis
├── api/
│   ├── app.py               # FastAPI app
│   └── routers/
│       ├── session.py       # NEW: Session endpoints
│       ├── video.py
│       ├── analysis.py
│       └── system.py
├── state/
│   ├── __init__.py
│   ├── session.py           # Session management
│   ├── memory.py            # Visual/conversation memory
│   └── global_state.py      # Singleton state
├── living_map/
│   ├── __init__.py
│   ├── topology.py          # Graph structure
│   └── traversal.py         # Path finding
├── grid_stacker/
│   └── stacker.py           # ENHANCED: Burned-in metadata
├── rag/
│   └── pipeline.py
└── config.py
```

## Next Steps (Phase 6: Refinements)

1. **Testing**: Unit tests for agents, integration tests for workflows
2. **Performance**: Caching, async optimization, batch processing
3. **Edge Cases**: Error handling, graceful degradation
4. **Monitoring**: Metrics, logging, health checks (COMPLETED: GET /health/detailed)
5. **Documentation**: API examples, deployment guide (UPDATED: README.md and IMPLEMENTATION_SUMMARY.md)
6. **PHI-4 Reasoning Integration**: Wire reasoning advisor into orchestrator workflow

## Recent Updates (Version 2.2)

### Bug Fixes
1. **Cluster Pulse Method**: Fixed `update_cluster_pulse()` to `set_cluster_pulse()` in `cluster_analyst.py`
2. **Video Registry Type**: Fixed `get_all_videos()` return type handling (list, not dict)
3. **Keyframe Limiting**: Fixed 23 keyframes being sent when strategy specified 18 frames

### New Features
1. **Payload Optimizer**: 3-stage optimization to meet PHI-4 API limits
2. **Reasoning Advisor**: PHI-4 reasoning model integration for parameter selection
3. **Health Check System**: Comprehensive subsystem validation via GET /health/detailed
4. **Enhanced Diagnostics**: Cluster pulse now provides helpful messages when data is missing

### Architecture Additions
- `src/utils/payload_optimizer.py`: Image payload optimization
- `src/utils/azure_inspector.py`: Azure resource diagnostics
- `src/rag/reasoning_advisor.py`: PHI-4 reasoning for parameters
- `src/api/routers/system.py`: Enhanced with detailed health check endpoint
- `src/storage/azure_bootstrap.py`: Added connection validation function
