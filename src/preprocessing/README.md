# Preprocessing Module

Three public endpoints coordinate the preprocessing workflow:
1. `/preprocessing/keyframes` – runs the hybrid motion/texture extractor.
2. `/preprocessing/embeddings` – generates CLIP embeddings for extracted keyframes.
3. `/preprocessing/upload` – ensures preprocessing is available, uploads keyframe images to Azure Blob Storage, and posts the consolidated metadata bundle to the external insights API.

While the endpoints can be called individually, the upload route now orchestrates missing steps automatically, so the client only needs to supply identifiers.

## 1. Keyframe Extraction
- Uses the hybrid pipeline in `keyframes/` (MOG2 + LBP + adaptive thresholds).
- Configuration: merged YAML files under `keyframes/config/`.
- Output: `output_keyframes/<video_id>/kf_<ms>ms.jpg` plus optional debug artefacts.

Example:
```json
POST /preprocessing/keyframes
{ "video_path": "C:/videos/sample.mp4" }
```

## 2. Embeddings (CLIP)
- Configuration: `embeddings/config.yml` (model name, batch size, device selection).
- Returns normalized vectors with metadata fields (`embedding_model`, `embedding_dim`).

Example:
```json
POST /preprocessing/embeddings
{ "video_path": "C:/videos/sample.mp4" }
```

## 3. Upload & Metadata Post
- Image upload uses `azure_blob/upload_keyframe_images()` to store binaries under `<prefix>/<cluster>/<camera>/keyframes/<uuid>.jpg`.
- Metadata post sends a single JSON document to the Render backend (`VIDEO_METADATA_ENDPOINT`, defaults to `https://insights-backend-p32b.onrender.com/api/videos`).
- Request body can omit `keyframes`; caches and on-demand preprocessing fill them in.

Minimal request:
```json
POST /preprocessing/upload
{
  "video_id": "C:/videos/siteA_cam01.mp4",
  "cluster_id": "siteA",
  "camera_id": "cam01"
}
```

The service will:
1. Resolve or derive the video id.
2. Extract keyframes and embeddings if absent.
3. Upload keyframe images to Azure.
4. Post an aggregated metadata payload containing blob names, embeddings, timestamps, and analysis fields (objects, lighting, anomalies, events, crowd density/behaviour).

## Environment Variables
- `AZURE_STORAGE_CONNECTION_STRING` – Azure Storage connection string (required if not set in YAML).
- `VIDEO_METADATA_ENDPOINT` – Override the default metadata API endpoint.

## Notes
- CLIP weights download on the first embedding request; subsequent calls use the local Hugging Face cache.
- The metadata post surfaces the HTTP response body in any raised exception to simplify troubleshooting.
- Use the manual script (`python -m src.preprocessing.test_upload`) to run the full pipeline end-to-end during development.
