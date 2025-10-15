# Azure Upload Helpers

This package provides helpers used by the preprocessing API to deliver artefacts generated from videos:

1. **`upload_keyframe_images`** – uploads keyframe binaries to Azure Blob Storage using the configured container & prefix.
2. **`upload_keyframe_metadata`** – posts a single metadata bundle for the video to the Render backend (`VIDEO_METADATA_ENDPOINT`).
3. **`upload_keyframe_bundle`** – convenience wrapper that invokes both of the above and returns their responses.
4. **Cleanup helpers** – `flush_cluster`, `flush_camera`, and `delete_keyframe_assets` remove previously uploaded Azure assets.

## Configuration Files
- `images_config.yml` – container, folder prefix, and connection string overrides for image uploads.
- `metadata_config.yml` – optional alternative configuration (currently used for compatibility; metadata posts primarily rely on `VIDEO_METADATA_ENDPOINT`).
- `config.yml` – legacy fallback shared by both flows.

If `connection_string` is omitted in YAML, set the `AZURE_STORAGE_CONNECTION_STRING` environment variable before running the service.

## Azure Layout
```
<container>
└── <cluster-id>
      └── <camera-id>
            └── keyframes/
                  ├── <uuid>.jpg
                  └── ...
```

## Metadata Payload (HTTP POST)
Example body sent to Render:
```json
{
  "videoId": "vid-123",
  "clusterId": "siteA",
  "camId": "cam01",
  "images": {
    "uploaded": true,
    "count": 4,
    "totalBytes": 123456,
    "keyFrames": [
      {
        "id": "b5f...",
        "blobName": "keyframes/b5f....jpg",
        "timestamp": 12.34,
        "capturedAt": "2025-10-15T04:51:10Z",
        "embeddings": [0.1, 0.2],
        "objectsDetected": ["person"],
        "lighting": "bright",
        "crowdDensity": "medium"
      }
    ]
  }
}
```

Set `VIDEO_METADATA_ENDPOINT` if the target API differs from the default `https://insights-backend-p32b.onrender.com/api/videos`.

Any non-2xx response from the metadata service raises a `RuntimeError` containing the upstream response body for quick diagnosis.
