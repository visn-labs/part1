# Preprocessing Module

Provides three stages:
1. Keyframe extraction (`/preprocessing/keyframes`)
2. Embedding generation (`/preprocessing/embeddings`) using CLIP
3. Azure Blob upload (`/preprocessing/upload`) of a JSON bundle containing keyframe metadata + embeddings.

## 1. Keyframe Extraction
- Logic: simple motion-based difference similar to v0 hybrid baseline (simplified).
- Config: `keyframes/config.yml`
- Output folder: `output_keyframes/<video_id>/kf_<ms>ms.jpg`

Request:
```json
POST /preprocessing/keyframes
{ "video_path": "C:/videos/sample.mp4" }
```
Response includes list of `{ timestamp, file }`.

## 2. Embeddings (CLIP)
- Loads model from `embeddings/config.yml` (`model_name` + `batch_size`).
- Normalized feature vectors.

Request:
```json
POST /preprocessing/embeddings
{ "video_path": "C:/videos/sample.mp4" }
```
Response items: `{ timestamp, file, embedding: [..] }`.

## 3. Azure Blob Upload
- Bundles embedding list plus metadata: video_id, camera_id, processed_at.
- Each upload creates a JSON blob: `<folder_prefix>/<video_id>/<uuid>.json`.
- Config: `azure_blob/config.yml` (or env var `AZURE_STORAGE_CONNECTION_STRING`).

Request:
```json
POST /preprocessing/upload
{
  "video_id": "sample",
  "camera_id": "cam_1",
  "keyframes": [ { "timestamp": 0.5, "file": "output_keyframes/sample/kf_500ms.jpg", "embedding": [ ... ] } ]
}
```

## Environment Variables
- `AZURE_STORAGE_CONNECTION_STRING` if not set in config.

## Notes
- For large videos, consider streaming & batch uploading.
- CLIP model download occurs on first call; cache persists in HuggingFace cache directory.
