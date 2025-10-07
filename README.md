# Project Insights v1

Comprehensive preprocessing & semantic enrichment pipeline for video intelligence. This version evolves the single-video prototype (v0) into a multi-video, configuration-driven system focusing on reproducibility, performance, and clean separation of concerns.

---
## High-Level Architecture
```
video.mp4 --> Keyframe Extraction (Hybrid Pipeline) --> Keyframes (.jpg)
          \                                                |
           \--> Embeddings (CLIP) -------------------------+--> Image Upload (Azure Blob)
                                                            --> Metadata/Embeddings JSON Upload
API (FastAPI) --------------------------------------------------------------^
```

### Core Modules
| Module | Path | Responsibility |
|--------|------|----------------|
| Keyframe Pipeline | `src/preprocessing/keyframes` | Two-stage hybrid motion+texture extraction with adaptive thresholds and LBP texture filtering. |
| Embeddings | `src/preprocessing/embeddings` | CLIP model based image embedding generation (normalized vectors). |
| Azure Blob Upload | `src/azure_blob` | Separate upload flows for images vs metadata bundle. |
| API Router | `src/preprocessing/router.py` | Exposes `/preprocessing/*` endpoints for keyframes, embeddings, upload. |
| Test Script | `src/preprocessing/test_upload.py` | Manual end-to-end verification CLI (extract → embed → upload). |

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
## Upload Layer (Azure Blob)
Two explicit public functions:
- `upload_keyframe_images()` → uploads JPEGs only, assigns UUID ids, returns list with blob names & sizes.
- `upload_keyframe_metadata()` → uploads a JSON bundle containing embeddings, keyframe ids, image references, counts, processing metadata.
- `upload_keyframe_bundle()` → backward-compatible single call (internally invokes the two-step sequence).

Bundle schema (excerpt):
```json
{
  "schema_version": "1.0.0",
  "video": {"id": "...", "camera_id": "..."},
  "processing": {"processed_at": "...Z", "pipeline": "hybrid_motion_texture_v1", "embedding_model": "...", "embedding_dim": 512},
  "counts": {"keyframes": 42, "image_bytes": 1234567},
  "config_fingerprint": {"adaptive": true, "container": "video-keyframes", "folder_prefix": "keyframes"},
  "keyframes": [
    {"id": "uuid", "timestamp": 4.32, "stage": "texture", "embedding": [...], "image": {"blob_name": "...", "size_bytes": 54321}}
  ],
  "extra": {"...": "..."}
}
```

Error resilience:
- Missing or invalid connection string triggers explicit guidance (distinguishes portal URL vs real connection string).

---
## FastAPI Endpoints
| Endpoint | Method | Purpose |
|----------|--------|---------|
| `/preprocessing/keyframes` | POST | Run hybrid extraction for a local video path. |
| `/preprocessing/embeddings` | POST | Generate embeddings for previously extracted keyframes. |
| `/preprocessing/upload` | POST | (Legacy) Single call upload (images + metadata). |

Future enhancement: expose separate image + metadata upload endpoints once client workflow stabilizes.

---
## Manual End-to-End Test Script
`python -m preprocessing.test_upload --video path/to/video.mp4 --video-id my_id`
Steps executed:
1. Extract keyframes
2. Generate embeddings
3. Upload images (assign ids)
4. Upload metadata JSON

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
python -m preprocessing.test_upload --video sample.mp4 --video-id sample01 --dry-run

# With actual upload
set AZURE_STORAGE_CONNECTION_STRING=DefaultEndpointsProtocol=...;AccountName=...;AccountKey=...;EndpointSuffix=core.windows.net
python -m preprocessing.test_upload --video sample.mp4 --video-id sample01
```

---
## License / Usage
Internal project (license section placeholder). Add license details before external distribution.

---
## Contact
For architecture or pipeline questions: open an issue or contact the engineering team lead.
