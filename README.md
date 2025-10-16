# Project Insights v1

Comprehensive preprocessing & semantic enrichment pipeline for video intelligence. This version evolves the single-video prototype (v0) into a multi-video, configuration-driven system focusing on reproducibility, performance, and clean separation of concerns.

---
## High-Level Architecture
```
video.mp4 --> Keyframe Extraction (Hybrid Pipeline) --> Keyframes (in-memory JPEG buffers)
          \                                                |
           \--> Embeddings (CLIP) -------------------------+--> Image Upload (Azure Blob)
                                                            --> Metadata API Post (Render backend)
API (FastAPI) --------------------------------------------------------------^
```

### Core Modules
| Module | Path | Responsibility |
|--------|------|----------------|
| Keyframe Pipeline | `src/preprocessing/keyframes` | Two-stage hybrid motion+texture extraction with adaptive thresholds and LBP texture filtering. Emits JPEG byte buffers ready for upload (no temp files). |
| Embeddings | `src/preprocessing/embeddings` | CLIP model based image embedding generation (normalized vectors). |
| Azure Blob Upload | `src/azure_blob` | Handles keyframe image uploads and posts consolidated metadata to the Render backend. |
| API Router | `src/preprocessing/router.py` | Exposes `/preprocessing/*` endpoints, auto-runs preprocessing on demand, and orchestrates uploads + metadata post. |
| Scoring | `src/preprocessing/scoring.py` | Aggregates per-frame motion metrics into normalized 1–100 “video richness” scores. |
| Test Script | `src/preprocessing/test_upload.py` | Manual end-to-end verification CLI (extract → embed → upload/post). |

---
## Configuration Philosophy
All tunable parameters live in YAML. Request bodies and code do NOT override internal pipeline settings except for specifying the target video path and optional config directory location.

### Keyframe Config Files (`src/preprocessing/keyframes/config/`)
- `base.yml` – global defaults (frame sampling, output dirs, morphological kernel sizes)
- `stage1.yml` – motion detection (MOG2 parameters, motion count thresholds)
- `stage2.yml` – texture refinement (LBP parameters, secondary thresholds)
- `adaptive.yml` – adaptive threshold controller (window sizes, EMA smoothing, sensitivity)
- `debug.yml` – enables optional artifacts (masks, intermediate images)
- `streaming.yml` – placeholder for future real-time ingestion tuning

Merged order (later overrides earlier): `base` → `stage1` → `stage2` → `debug` → `adaptive` (+ future profile overlays).

### Embeddings
`src/preprocessing/embeddings/config.yml` – contains CLIP model name and batch size.

### Blob Storage
Separate YAMLs distinguish concerns:
- `src/azure_blob/images_config.yml` – image uploads (folder prefix, container)
- `src/azure_blob/metadata_config.yml` – metadata JSON uploads
- Legacy fallback: `src/azure_blob/config.yml`
If `connection_string` is null, environment variable `AZURE_STORAGE_CONNECTION_STRING` must be set.

---
## Keyframe Extraction Details
Hybrid two-stage approach optimizing signal/noise ratio:
1. Stage 1 (Motion):
   - OpenCV MOG2 background subtraction
   - Morphological open/close (cached kernel) to reduce noise
   - Motion magnitude / foreground pixel count thresholding
2. Stage 2 (Texture):
   - Local Binary Pattern (vectorized single-pass implementation)
   - Optional secondary motion mask combination
   - Additional threshold gating for visual diversity
3. Adaptive Thresholds:
   - Sliding window statistics (mean/std) + EMA smoothing
   - Dynamic adjustment after min history frames
4. Output:
   - Per-video directory under configurable root (e.g., `output_keyframes/<video_id>`)
   - Filenames encode timestamp (`kf_<ms>ms.jpg`)
   - Optional saved masks if debug enabled

Performance optimizations:
- Vectorized LBP (no nested pixel Python loops)
- Reused morphology kernel (cache)
- Minimal per-frame allocations

---
## Embeddings
- Model: CLIP (default `openai/clip-vit-base-patch32`)
- Batched inference (configurable batch size)
- L2-normalized vectors
- Metadata per keyframe: `embedding_model`, `embedding_dim`

---
## Upload Layer & Metadata Post
Public helper functions:
- `upload_keyframe_images()` → uploads raw images to `/<container>/<prefix>/<cluster>/<camera>/keyframes/<uuid>.ext` on Azure Blob Storage. Accepts in-memory buffers (preferred) and gracefully falls back to legacy file paths when present.
- `upload_keyframe_metadata()` → aggregates all keyframe metadata for the request and posts a single JSON payload to `https://insights-backend-p32b.onrender.com/api/videos` (endpoint overridable via `VIDEO_METADATA_ENDPOINT`).
- `upload_keyframe_bundle()` → convenience wrapper that first uploads images, then posts metadata, returning both responses.
- `flush_cluster()` / `flush_camera()` / `delete_keyframe_assets()` → lifecycle helpers for removing previously uploaded Azure assets.

Azure layout (images only):
```
<container>
└── <cluster-id>
         └── <camera-id>
                  └── keyframes/
                           ├── <keyframe-uuid>.jpg
                           └── ...
```

Metadata payload structure (POST body):
```json
{
   "videoId": "<video_id>",
   "clusterId": "<cluster_id>",
   "camId": "<camera_id>",
   "images": {
      "uploaded": true,
      "count": 4,
      "totalBytes": 123456,
      "keyFrames": [
         {
            "id": "<uuid>",
            "blobName": "keyframes/<uuid>.jpg",
            "timestamp": 12.34,
            "capturedAt": "2025-10-15T04:51:10Z",
            "embeddings": [0.1, 0.2, ...],
            "score": 74.2,
            "objectsDetected": ["person"],
            "lighting": "bright",
            "events": ["entry"],
            "crowdDensity": "medium",
            "crowdBehaviour": "calm"
         }
      ]
   }
}
```

### Video Scoring Workflow

Every video processed by the hybrid pipeline now records per-frame motion statistics that feed a normalized richness score:

1. **Real-time collection** – each analysed frame pushes a record containing the Stage‑1 motion score and the adaptive high threshold into an in-memory series.
2. **Anomaly detection** – frames where `motion > adaptive_high` register an occurrence; their intensity is logged as `log(motion - adaptive_high)` to avoid extreme spikes dominating the outcome.
3. **Score synthesis** – once the video finishes processing, the pipeline aggregates:
   - `occurrences` (total anomaly frames)
   - `sum_intensities`
   - `average_motion`
   - `raw_score = sum_intensities * occurrences * log(average_motion)`
4. **Normalization** – the raw score is divided by a configurable calibration constant (default `5000.0`) and scaled to a 1–100 range. Results are clamped to stay within bounds.

The normalized score is stamped onto every keyframe metadata record (`"score"`) during the upload sequence and cached alongside the preprocessing artefacts.

#### Accessing scores

- Every keyframe posted to the insights metadata API now contains a `score` computed from the frame-level anomaly intensity.
- Aggregated statistics remain available inside the preprocessing cache for internal use (e.g., logging), but no public endpoint is exposed.

If you need to tune how quickly scores saturate, override `scoring_calibration` in the keyframe YAML profile.

If the Render service returns an error, the response body is surfaced in the exception for easier debugging.

---
## FastAPI Endpoints
| Endpoint | Method | Purpose |
|----------|--------|---------|
| `/preprocessing/keyframes` | POST | Run hybrid extraction for a local video path. |
| `/preprocessing/embeddings` | POST | Generate embeddings for previously extracted keyframes. |
| `/preprocessing/upload` | POST | Ensures preprocessing is available, uploads images to Azure, and posts aggregated metadata to the Render backend. Optional `metadata_timeout` overrides the default 120s metadata POST timeout. |
| `/preprocessing/storage/clusters/{cluster_id}` | DELETE | Remove all keyframes + JSON for a cluster. |
| `/preprocessing/storage/clusters/{cluster_id}/cameras/{camera_id}` | DELETE | Remove assets for a specific camera. |
| `/preprocessing/storage/clusters/{cluster_id}/cameras/{camera_id}/keyframes/{keyframe_id}` | DELETE | Remove a single keyframe image + JSON by id. |

Upload requests now only require identifiers:
```json
POST /preprocessing/upload
{
   "video_id": "C:/videos/siteA_cam01.mp4",
   "cluster_id": "siteA",
   "camera_id": "cam01",
   "metadata_timeout": 90
}
```
If preprocessing artefacts are missing, the service extracts keyframes and embeddings automatically before uploading and posting metadata.

Timeouts when posting metadata to the Render backend surface as HTTP 504 responses rather than server crashes, allowing clients to retry or handle partial success gracefully.

### Running the API locally
```cmd
cd project_insights_v1
uvicorn src.main:app --host 0.0.0.0 --port 8000 --reload
```
The `src.main` module registers the preprocessing router and exposes a `/health` readiness endpoint.

Future enhancement: expose separate image + metadata upload endpoints once client workflow stabilizes.

---
## Manual End-to-End Test Script
`python -m src.preprocessing.test_upload --video path/to/video.mp4 --video-id my_id --cluster-id siteA --camera-id cam01`
Steps executed:
1. Extract keyframes (buffers retained in memory, not saved to disk)
2. Generate embeddings
3. Upload images to Azure (assign ids)
4. Post metadata bundle to Render backend

Flags: `--dry-run`, `--limit`, `--config-keyframes`, `--config-embeddings`, `--config-blob`.

---
## Remaining Roadmap Items
- Pipeline profile selection logic (profile overlays, e.g., `fast`, `quality`)
- Minimal automated tests (adaptive threshold stability, stage transition correctness, upload contract)
- Compliance summary documenting parity with v0 and YAML-only enforcement
- Real config fingerprint (hash of merged YAML contents)
- SAS token / Managed Identity auth path for Azure uploads
- Streaming ingestion mode & partial/incremental updates

---
## Operational Notes
Environment variables commonly used:
- `AZURE_STORAGE_CONNECTION_STRING` (if not populated in YAML)
- `VIDEO_METADATA_ENDPOINT` (override default Render API URL for metadata posts)
- `HF_HUB_DISABLE_SYMLINKS_WARNING=1` (optional on Windows to silence cache warnings)

Hardware considerations:
- CLIP model load dominates first-run latency (model weight download & CPU/GPU init)
- Vectorized LBP + MOG2 keep per-frame cost low; GPU speeds embeddings only.

---
## Security & Compliance
- Connection string kept out of repository (null in YAML); prefer env injection.
- Potential future secret store integration (Azure Key Vault) recommended for production.
- No runtime config overrides through API preventing silent drift from reviewed YAML.

---
## Contributing
1. Add or modify YAML config rather than embedding constants in code.
2. Keep new pipeline stages isolated in `stages/` with focused unit tests.
3. When expanding upload schema, maintain backward-compatible fields or version `schema_version`.
4. Run the manual test script after substantial pipeline or schema changes.

---
## Quick Start (Development)
```
# (Windows CMD example)
python -m src.preprocessing.test_upload --video sample.mp4 --video-id sample01 --dry-run

# With actual upload
set AZURE_STORAGE_CONNECTION_STRING=DefaultEndpointsProtocol=...;AccountName=...;AccountKey=...;EndpointSuffix=core.windows.net
set VIDEO_METADATA_ENDPOINT=https://insights-backend-p32b.onrender.com/api/videos
python -m src.preprocessing.test_upload --video sample.mp4 --video-id sample01
```