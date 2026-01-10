# Insights V2 - State-Aware Agentic Video Analysis Platform

A comprehensive video analysis system featuring a state-aware agentic architecture with spatial reasoning, living camera maps, and intelligent multi-agent orchestration for surveillance video analysis.

---

## Table of Contents

1. [Overview](#overview)
2. [Architecture](#architecture)
3. [Installation](#installation)
4. [Configuration](#configuration)
5. [Running the Application](#running-the-application)
6. [API Workflow](#api-workflow)
7. [API Reference](#api-reference)
8. [Grid Stacking System](#grid-stacking-system)
9. [Multi-Agent System](#multi-agent-system)
10. [Azure Storage Structure](#azure-storage-structure)
11. [Testing](#testing)
12. [Configuration Reference](#configuration-reference)
13. [License](#license)

---

## Overview

Insights V2 provides an end-to-end pipeline for intelligent video analysis:

1. **Video Processing**: Extract significant keyframes using hybrid motion/texture detection
2. **Grid Stacking**: Arrange keyframes into NxN temporal grids with burned-in metadata
3. **Azure Storage**: Upload keyframes to Azure Blob Storage with ClusterID/CameraID/VideoID hierarchy
4. **RAG Analysis**: Use PHI-4 multimodal model for summarization, reasoning, and metadata generation
5. **State Management**: Persistent sessions with visual memory and conversation history
6. **Living Map**: Graph-based camera topology with travel time learning
7. **Multi-Agent System**: Specialized agents for orchestration, reasoning, tracking, and summarization

### Key Features in Version 2

- **Consistent Video IDs**: Deterministic video IDs based on content hash ensure same video always maps to same Azure storage location
- **Implicit Sessions**: Sessions are created automatically when needed - no explicit session creation required
- **Smart Keyframe Retrieval**: System automatically determines which keyframes to retrieve based on cluster/camera/time context
- **Cross-Session Video Access**: Video IDs persist across sessions, eliminating need for repeated uploads

---

## Architecture

```
insights_v2/
├── src/
│   ├── __init__.py
│   ├── main.py                  # Application entry point
│   ├── config.py                # Centralized configuration
│   │
│   ├── api/                     # FastAPI application
│   │   ├── app.py               # App setup with lifespan management
│   │   └── routers/
│   │       ├── video.py         # Video processing endpoints
│   │       ├── analysis.py      # Analysis endpoints (summarize, reason, metadata)
│   │       ├── system.py        # Health, config, system endpoints
│   │       └── session.py       # Session-aware agentic endpoints
│   │
│   ├── state/                   # State management module
│   │   ├── session.py           # SessionState, SessionManager
│   │   ├── memory.py            # VisualMemory, ConversationHistory
│   │   └── global_state.py      # GlobalState singleton, ClusterPulse
│   │
│   ├── living_map/              # Spatial reasoning module
│   │   ├── topology.py          # CameraNode, CameraEdge, ClusterTopology
│   │   └── traversal.py         # PathFinder, SpatialQuery
│   │
│   ├── agents/                  # Multi-agent system
│   │   ├── orchestrator.py      # Central routing and intent parsing
│   │   ├── context_scout.py     # Spatiotemporal search planning
│   │   ├── visual_reasoning.py  # Recursive grid analysis
│   │   ├── summarizer.py        # Context-aware summarization
│   │   ├── cartographer.py      # Living map updater
│   │   └── cluster_analyst.py   # Periodic cluster pulse generator
│   │
│   ├── keyframes/               # Keyframe extraction
│   │   ├── extract.py           # Main extraction interface
│   │   ├── hybrid_pipeline.py   # Motion/texture pipeline
│   │   ├── adaptive_threshold.py # Dynamic thresholds
│   │   └── stages/
│   │       ├── stage1.py        # Motion detection
│   │       └── stage2.py        # Texture analysis
│   │
│   ├── grid_stacker/            # Grid stacking module
│   │   └── stacker.py           # NxN grid creation with burned-in metadata
│   │
│   ├── storage/                 # Azure Blob Storage
│   │   ├── client.py            # Storage client
│   │   ├── uploader.py          # Batch upload utilities
│   │   ├── video_registry.py    # Persistent video ID registry
│   │   └── retrieval.py         # Smart keyframe retrieval service
│   │
│   ├── rag/                     # RAG pipeline
│   │   ├── pipeline.py          # Grid-aware RAG
│   │   └── reasoning_advisor.py # PHI-4 reasoning for parameter optimization
│   │
│   ├── prompts/                 # Prompt templates
│   │   └── templates.py         # Grid-aware prompts for PHI-4
│   │
│   └── utils/                   # Utilities
│       ├── scoring.py           # Video scoring
│       ├── payload_optimizer.py # Image payload optimization
│       └── azure_inspector.py   # Azure resource diagnostics
│
├── tests/                       # Test suite
├── requirements.txt
└── README.md
```

---

## Installation

### Prerequisites

- Python 3.10 or higher
- Azure Storage account (for cloud storage)
- Azure OpenAI or PHI-4 model endpoint (for analysis)

### Setup Steps

```bash
# Navigate to project directory
cd insights_v2

# Create virtual environment
python -m venv venv

# Activate virtual environment
# Windows:
venv\Scripts\activate
# Linux/Mac:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

---

## Configuration

Create a `.env` file in the project root or set environment variables directly:

```bash
# Azure Storage (required for cloud storage)
AZURE_STORAGE_CONNECTION_STRING=your-connection-string
AZURE_BLOB_CONTAINER=video-keyframes

# PHI-4 Model (required for analysis)
AZURE_PHI_ENDPOINT=https://your-endpoint/v1/chat/completions
AZURE_PHI_API_KEY=your-api-key

# Optional settings
DEFAULT_GRID_SIZE=2
MAX_KEYFRAMES=1000
JPEG_QUALITY=90
SESSION_TIMEOUT_MINUTES=30
```

---

## Running the Application

### Development Mode

```bash
uvicorn src.main:app --reload --port 8000
```

### Production Mode

```bash
uvicorn src.main:app --host 0.0.0.0 --port 8000 --workers 4
```

### Alternative Method

```bash
python -m uvicorn src.main:app --reload --port 8000
```

### API Documentation

Once running, access the interactive documentation:

- Swagger UI: http://localhost:8000/docs
- ReDoc: http://localhost:8000/redoc
- Health Check: http://localhost:8000/health

---

## API Workflow

### Simplified Workflow (Recommended)

The system now supports a simplified workflow where sessions are created automatically and video IDs are optional for analysis:

```
STEP 1: Process Video
    POST /video/process
    Input: video_path, cluster_id, camera_id
    Output: video_id (deterministic, persistent)

STEP 2: Analyze (session auto-created)
    POST /analyze
    Input: prompt, cluster_id (or video_id)
    Output: analysis results

    Note: Sessions are created automatically.
    Note: video_id is optional if cluster_id/camera_id provided.
```

### Full Workflow

```
+------------------------------------------------------------------+
|                      COMPLETE WORKFLOW                           |
+------------------------------------------------------------------+
|                                                                  |
|  Step 1: POST /video/process                                     |
|          - Process video, extract keyframes, upload to Azure     |
|          - Returns: video_id (deterministic, reusable)           |
|                                                                  |
|  Step 2: POST /analyze                                           |
|          - Provide: prompt + (video_id OR cluster_id/camera_id)  |
|          - Session created automatically if not provided         |
|          - System retrieves relevant keyframes automatically     |
|                                                                  |
|  Step 3: (Optional) Additional operations:                       |
|          - POST /track: Track entities across cameras            |
|          - GET /cluster/{id}/pulse: Get cluster activity         |
|          - POST /video/{id}/summarize: Get video summary         |
|          - POST /video/{id}/reason: Ask questions about video    |
|                                                                  |
+------------------------------------------------------------------+
```

### Key Workflow Features

1. **Deterministic Video IDs**: Same video always produces the same video_id, enabling cross-session access
2. **Automatic Session Management**: No need to explicitly create sessions
3. **Smart Keyframe Retrieval**: System determines which keyframes to use based on context
4. **Flexible Analysis Input**: Provide video_id for specific video, or cluster_id/camera_id for broader context

---

## API Reference

### Analysis Endpoint (Primary)

#### POST /analyze

Intelligent video analysis with automatic keyframe retrieval.

**Request:**
```json
{
    "prompt": "What activity is happening in this area?",
    "cluster_id": "building_a",
    "camera_id": "entrance_cam",
    "video_id": null,
    "time_start": null,
    "time_end": null
}
```

**Parameters:**
- `prompt` (required): Natural language query for analysis
- `video_id` (optional): Specific video to analyze. If provided, uses that video's keyframes
- `cluster_id` (optional): Cluster context. If provided without video_id, retrieves keyframes from cluster
- `camera_id` (optional): Camera context. Used with cluster_id to narrow retrieval
- `time_start` (optional): Start of time range (ISO format)
- `time_end` (optional): End of time range (ISO format)

**Response:**
```json
{
    "session_id": "sess_auto_abc123",
    "video_id": "building_a_entrance_cam_abc123def456",
    "intent": {"mode": "reasoning", "intricacy": "medium"},
    "strategy": {"grid_size": 2, "max_grids": 5},
    "result": "Analysis results...",
    "evidence": [],
    "agents_used": ["visual_reasoning"],
    "processing_time_ms": 1250
}
```

### Video Processing

#### POST /video/process

Process a video file to extract keyframes and upload to Azure.

**Request:**
```json
{
    "video_path": "C:/Videos/sample.mp4",
    "cluster_id": "building_a",
    "camera_id": "entrance_cam",
    "upload_to_azure": true,
    "max_keyframes": 1000,
    "min_frame_gap": 5,
    "motion_threshold": null,
    "texture_threshold": null,
    "comments": "Morning recording",
    "location_description": "Main entrance"
}
```

**Response:**
```json
{
    "video_id": "building_a_entrance_cam_abc123def456",
    "video_path": "C:/Videos/sample.mp4",
    "cluster_id": "building_a",
    "camera_id": "entrance_cam",
    "keyframe_count": 156,
    "duration_seconds": 120.5,
    "azure_uploaded": true,
    "azure_blob_prefix": "keyframes/building_a/entrance_cam/keyframes",
    "processing_time_seconds": 45.2
}
```

**Notes:**
- `video_id` is deterministic based on video content hash
- Same video processed multiple times returns same video_id
- If video already processed, returns cached result immediately

#### GET /video/{video_id}/status

Check if a video has been processed.

#### GET /video/{video_id}/keyframes

Get the list of keyframes for a processed video.

#### DELETE /video/{video_id}

Remove a video from the in-memory store.

### Direct Analysis Endpoints

#### POST /video/{video_id}/summarize

Generate a summary of video content.

**Request:**
```json
{
    "query": "Focus on people movements",
    "grid_size": 2
}
```

#### POST /video/{video_id}/reason

Answer questions about video content.

**Request:**
```json
{
    "question": "How many people appear in the video?",
    "grid_size": 2
}
```

#### POST /video/{video_id}/metadata

Generate structured metadata for video content.

### Tracking Endpoint

#### POST /track

Plan multi-camera entity tracking search.

**Request:**
```json
{
    "entity_description": "person in blue jacket",
    "origin_camera": "entrance_cam",
    "origin_time": "2026-01-09T14:30:00Z",
    "cluster_id": "building_a",
    "direction": "forward",
    "max_travel_time": 300.0
}
```

### Cluster Endpoints

#### GET /cluster/{cluster_id}/pulse

Get cluster activity summary.

**Query Parameters:**
- `period_hours` (optional): Number of hours to analyze (default: 1)

**Response:**
```json
{
    "cluster_id": "building_a",
    "summary": "Activity summary...",
    "activity_level": "normal",
    "camera_activity": {},
    "peak_times": [],
    "quiet_times": [],
    "patterns": [],
    "anomalies": [],
    "generated_at": "2026-01-10T12:00:00Z"
}
```

**Note**: Cluster pulse relies on visual memory populated during video analysis. If no analysis has been run, the endpoint provides diagnostic messages and suggests next steps.

#### GET /cluster/{cluster_id}/overview

Get cluster spatial overview including camera topology.

### System Health Endpoints

#### GET /health

Basic health check endpoint.

**Response:**
```json
{
    "status": "healthy",
    "timestamp": "2026-01-10T12:00:00Z"
}
```

#### GET /health/detailed

Comprehensive system health check validating all subsystems.

**Response:**
```json
{
    "status": "healthy",
    "checks": {
        "azure_storage": {"status": "healthy", "message": "Connected"},
        "video_registry": {"status": "healthy", "videos": 42, "clusters": 3},
        "living_map": {"status": "healthy", "clusters": 3, "cameras": 15},
        "phi4_config": {"status": "healthy", "endpoint": "configured"}
    },
    "warnings": [],
    "errors": []
}
```

**Status Values:**
- `healthy`: All systems operational
- `degraded`: Some non-critical systems unavailable
- `unhealthy`: Critical systems unavailable

**Subsystems Checked:**
1. **Azure Storage**: Blob storage connection validation
2. **Video Registry**: Video count and cluster availability
3. **Living Map**: Camera topology status
4. **PHI-4 Configuration**: API endpoint validation

### Session Endpoints (Optional)

#### POST /session

Explicitly create a new session (optional - sessions are auto-created).

#### GET /session/status

Get current session status.

#### POST /session/location

Set user location context.

---

## Grid Stacking System

### Overview

The grid stacker arranges keyframes into NxN images preserving temporal order:

```
For n=2 (2x2 grid):
+----------+----------+
| Frame 1  | Frame 2  |
| (0.0s)   | (2.5s)   |
+----------+----------+
| Frame 3  | Frame 4  |
| (5.0s)   | (7.5s)   |
+----------+----------+

Reading order: Left to Right, Top to Bottom
Top-left = earliest frame, Bottom-right = latest frame
```

### Benefits

1. **Token Efficiency**: Multiple frames in one image reduces API calls
2. **Temporal Awareness**: PHI-4 sees frame sequence in spatial layout
3. **Context Preservation**: Full resolution keyframes without downscaling
4. **Pattern Recognition**: Model can detect changes across frames

### Burned-In Metadata

Each frame in the grid includes burned-in metadata:
- Frame ID (F01, F02, F03...)
- Timestamp
- Camera name

```
+------------------+------------------+
| F01 | 00:00:00  | F02 | 00:02:30  |
| entrance_cam     | entrance_cam     |
+------------------+------------------+
| F03 | 00:05:00  | F04 | 00:07:30  |
| entrance_cam     | entrance_cam     |
+------------------+------------------+
```

---

## Multi-Agent System

### Agent Overview

| Agent | Purpose |
|-------|---------|
| Orchestrator | Central router, intent parsing, grid strategy selection |
| Keyframe Discovery | Intelligent analysis of queries to determine which data to fetch |
| Context Scout | Plans spatiotemporal searches across cameras |
| Visual Reasoning | Analyzes grids with recursive state support |
| Summarizer | Generates context-aware summaries |
| Cartographer | Updates living map from movement observations |
| Cluster Analyst | Generates periodic cluster pulse reports |

### Keyframe Discovery Agent

The Keyframe Discovery Agent analyzes user queries to determine which keyframes to retrieve when no explicit video_id, cluster_id, or camera_id is provided.

**Query Analysis:**
- Extracts location hints (e.g., "entrance", "parking", "elevator")
- Identifies time references (e.g., "morning", "yesterday", "last hour")
- Uses session context (previous interactions, tracked entities)
- Consults video registry for available data

**Search Scopes:**
- `SPECIFIC_VIDEO`: Exact video_id provided
- `SPECIFIC_CAMERA`: cluster_id + camera_id provided
- `CLUSTER_WIDE`: Only cluster_id provided (samples from all cameras)
- `GLOBAL`: No context provided (samples from all available data)

**Example:**
```
Query: "What happened at the entrance this morning?"

Discovery Agent Analysis:
- Location hint: "entrance" -> Maps to entrance cameras
- Time hint: "this morning" -> 06:00-12:00 today
- Search scope: CLUSTER_WIDE with entrance camera priority
- Reasoning: "Query mentions 'entrance' - prioritizing entrance cameras"
```

### Living Map

The system maintains a dynamic graph of camera relationships:
- **Nodes**: Cameras with location, type, field of view, coverage zones
- **Edges**: Travel times between cameras (learned from observations)
- **Queries**: Shortest path, neighbors, entrance/exit cameras

### Payload Optimization

The payload optimizer enforces PHI-4 API constraints and optimizes image transmission:

**Constraints:**
- Maximum 5 images per API request (PHI-4 hard limit)
- Maximum payload size of 10 MB (target: 8 MB)

**Optimization Strategy (3 stages):**
1. **Quality Reduction**: Reduce JPEG quality from 100 to 75
2. **Downscaling**: Reduce image dimensions by 50% if still too large
3. **Count Reduction**: Limit number of grids if payload exceeds limits

The optimizer is automatically applied in all analysis methods before sending to PHI-4.

### Reasoning Advisor

The reasoning advisor uses PHI-4 reasoning model for dynamic parameter optimization:

**Purpose**: Analyze user queries to determine optimal grid parameters
- `grid_size` (n): 2x2, 3x3, or 4x4
- `max_grids`: Maximum number of grids to process
- `downscale_factor`: Image downscaling factor

**Strategy:**
- Primary: PHI-4 reasoning model call for intelligent parameter selection
- Fallback: Rule-based parameter selection when reasoning API unavailable

**Note**: Currently uses rule-based fallback by default. PHI-4 reasoning integration exists but is not yet wired into the orchestrator workflow.

---

## Azure Storage Structure

```
<container>/
└── <folder_prefix>/
    └── <cluster_id>/
        └── <camera_id>/
            └── <video_id>/
                └── keyframes/
                    ├── abc123.jpg
                    ├── def456.jpg
                    └── ...
```

### ID Hierarchy

The system maintains consistent IDs across all operations:

```
cluster_id: "building_a"
    └── camera_id: "entrance_cam"
            └── video_id: "building_a_entrance_cam_abc123def456"
                    └── keyframe_id: "building_a_entrance_cam_kf_0001"
```

The video_id is deterministically generated from the video content hash, ensuring:
- Same video always produces the same video_id
- Keyframes are permanently associated with their source video
- Cross-session access without re-uploading

This hierarchy is preserved in:
- Azure Blob Storage paths
- Registry records
- API responses
- Analysis results

---

## Testing

```bash
# Run all tests
pytest tests/ -v

# Run with coverage report
pytest tests/ --cov=src --cov-report=html
```

---

## Configuration Reference

| Variable | Default | Description |
|----------|---------|-------------|
| `AZURE_STORAGE_CONNECTION_STRING` | - | Azure Storage connection string |
| `AZURE_BLOB_CONTAINER` | `video-keyframes` | Container for keyframes |
| `AZURE_PHI_ENDPOINT` | - | PHI-4 multimodal model endpoint URL |
| `AZURE_PHI_API_KEY` | - | PHI-4 API key |
| `DEFAULT_GRID_SIZE` | `2` | Default NxN grid dimension |
| `MAX_GRID_SIZE` | `4` | Maximum allowed grid size |
| `MAX_KEYFRAMES` | `1000` | Maximum keyframes to extract per video |
| `JPEG_QUALITY` | `90` | JPEG encoding quality |
| `OUTPUT_DIR` | `./output` | Local output directory |
| `SESSION_TIMEOUT_MINUTES` | `30` | Session inactivity timeout |
| `MAX_GRIDS_PER_ANALYSIS` | `5` | Maximum grids per single analysis (PHI-4 API limit) |
| `MAX_PAYLOAD_SIZE_MB` | `10` | Maximum payload size for API requests |
| `TARGET_PAYLOAD_SIZE_MB` | `8` | Target payload size after optimization |

**Note**: `MAX_GRIDS_PER_ANALYSIS` is enforced by PHI-4 API constraint (maximum 5 images per request). The payload optimizer automatically applies quality reduction, downscaling, and count reduction to meet this limit.

---

## Complete Usage Example

```python
import httpx

BASE_URL = "http://localhost:8000"

# Step 1: Process a video
response = httpx.post(f"{BASE_URL}/video/process", json={
    "video_path": "C:/Videos/office_cam.mp4",
    "cluster_id": "building_a",
    "camera_id": "entrance_cam",
    "upload_to_azure": True,
    "max_keyframes": 1000,
})
result = response.json()
video_id = result["video_id"]
print(f"Video ID: {video_id}")
print(f"Keyframes: {result['keyframe_count']}")

# Step 2: Analyze (session auto-created)
# Option A: Analyze specific video
analysis = httpx.post(f"{BASE_URL}/analyze", json={
    "prompt": "What activity is visible?",
    "video_id": video_id,
})
print(analysis.json()["result"])

# Option B: Analyze by cluster/camera context
analysis = httpx.post(f"{BASE_URL}/analyze", json={
    "prompt": "Summarize recent activity at the entrance",
    "cluster_id": "building_a",
    "camera_id": "entrance_cam",
})
print(analysis.json()["result"])

# Step 3: Additional operations
# Track an entity
tracking = httpx.post(f"{BASE_URL}/track", json={
    "entity_description": "person in blue jacket",
    "origin_camera": "entrance_cam",
    "origin_time": "2026-01-09T14:30:00Z",
    "cluster_id": "building_a",
})

# Get cluster activity
pulse = httpx.get(f"{BASE_URL}/cluster/building_a/pulse")

# Direct video analysis
summary = httpx.post(f"{BASE_URL}/video/{video_id}/summarize", json={
    "query": "Summarize activity"
})
```

---

## License

MIT License - See LICENSE file for details.

---

## Version History

### Version 2.2 (Current)
- Payload optimizer with 3-stage optimization strategy
- PHI-4 API limit enforcement (5 images per request)
- Reasoning advisor for dynamic parameter selection
- Comprehensive health check system with subsystem validation
- Enhanced cluster pulse with diagnostic messages
- Bug fixes: cluster pulse method naming, video registry list handling

### Version 2.1
- Deterministic video IDs for cross-session persistence
- Automatic session creation (implicit sessions)
- Smart keyframe retrieval without mandatory video_id
- Video registry for persistent video tracking
- Keyframe limiting bug fix (23 frames to 18 frames)

### Version 2.0
- State management with persistent sessions
- Living map for camera topology
- Multi-agent orchestration system
- Cluster pulse monitoring
- Entity tracking across cameras

### Version 1.x
- Basic keyframe extraction
- Azure storage integration
- RAG pipeline with PHI-4
