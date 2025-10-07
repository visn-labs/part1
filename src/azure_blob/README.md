# Azure Blob Upload Submodule

Uploads a JSON bundle of keyframe embeddings.

Config: `config.yml`
- container_name
- folder_prefix
- connection_string (optional; fallback to AZURE_STORAGE_CONNECTION_STRING env var)

Blob JSON structure:
```json
{
  "video_id": "video1",
  "camera_id": "camA",
  "processed_at": "2025-10-07T12:00:00Z",
  "count": 42,
  "keyframes": [ {"timestamp": 0.5, "file": "output_keyframes/video1/kf_500ms.jpg", "embedding": [0.1, ...] } ],
  "extra": {}
}
```
