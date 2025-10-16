from __future__ import annotations
import base64
import copy
import os, json, datetime, uuid, mimetypes, pathlib
from typing import List, Dict, Any, Tuple, Iterable, Optional
import yaml
import requests


class MetadataUploadTimeout(RuntimeError):
    """Raised when posting keyframe metadata exceeds the configured timeout."""

    def __init__(self, endpoint: str, timeout: float | int, attempted_count: int):
        message = (
            f"Metadata upload to {endpoint} timed out after {timeout}s "
            f"while posting {attempted_count} keyframes"
        )
        super().__init__(message)
        self.endpoint = endpoint
        self.timeout = timeout
        self.attempted_count = attempted_count
from azure.storage.blob import BlobServiceClient, ContentSettings

def load_blob_config(path: str) -> Dict[str, Any]:
    with open(path,'r',encoding='utf-8') as f:
        raw = yaml.safe_load(f) or {}
    # fallback to env for connection string if not set
    if not raw.get('connection_string'):
        raw['connection_string'] = os.environ.get('AZURE_STORAGE_CONNECTION_STRING')
    # defaults
    raw.setdefault('container_name', 'video-keyframes')
    raw.setdefault('folder_prefix', 'keyframes')
    return raw


def _sanitize_segment(field: str, value: str | os.PathLike[str] | None) -> str:
    segment = (str(value) if value is not None else '').strip().strip('/')
    if not segment:
        raise ValueError(f"{field} must be provided and cannot be empty.")
    return segment


def _compose_path(parts: Iterable[str | None]) -> str:
    cleaned: List[str] = []
    for part in parts:
        if part is None:
            continue
        segment = str(part).strip()
        if not segment:
            continue
        cleaned.append(segment.strip('/'))
    return '/'.join(cleaned)

def _get_client(cfg: Dict[str, Any]) -> BlobServiceClient:
    conn = cfg.get('connection_string')
    if not conn:
        raise RuntimeError(
            "Azure storage connection string missing. Provide it via azure_blob/config.yml (connection_string:) or set AZURE_STORAGE_CONNECTION_STRING env."
        )
    # Basic validation: real connection strings contain key=value pairs separated by ';' and include AccountName
    if 'AccountName=' not in conn and ';' not in conn:
        raise ValueError(
            "The provided 'connection_string' doesn't look like a valid Azure Storage connection string. "
            "It appears you may have pasted a portal URL instead. Go to: Storage Account -> Access keys -> copy the full Connection string (looks like 'DefaultEndpointsProtocol=https;AccountName=...;AccountKey=...;EndpointSuffix=core.windows.net')."
        )
    try:
        return BlobServiceClient.from_connection_string(conn)
    except Exception as exc:  # pragma: no cover
        raise ValueError(
            "Failed to create BlobServiceClient from connection string. Double-check that it contains AccountName and AccountKey."
        ) from exc


def _upload_single_image(
    container_client,
    blob_path: str,
    *,
    local_path: str | None = None,
    data: bytes | bytearray | memoryview | None = None,
    content_type: str | None = None,
) -> Tuple[str, int]:
    """Upload image bytes to Azure and return (blob_name, size_bytes)."""
    if data is None:
        if not local_path:
            raise ValueError("Either local_path or data must be provided for image upload.")
        with open(local_path, 'rb') as f:
            data = f.read()
    if isinstance(data, memoryview):
        buffer = data.tobytes()
    else:
        buffer = bytes(data)
    size = len(buffer)
    if not content_type and local_path:
        content_type = mimetypes.guess_type(local_path)[0]
    mime = content_type or 'image/jpeg'
    container_client.upload_blob(
        name=blob_path,
        data=buffer,
        overwrite=True,
        content_settings=ContentSettings(content_type=mime)
    )
    return blob_path, size


def _coerce_buffer(value: Any) -> bytes | None:
    if value is None:
        return None
    if isinstance(value, (bytes, bytearray)):
        return bytes(value)
    if isinstance(value, memoryview):
        return value.tobytes()
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return None
        try:
            return base64.b64decode(stripped, validate=True)
        except Exception:
            return stripped.encode('latin1')
    return None

# --------------------------------------------------------------------------------------
# Function 1: Upload ONLY keyframe images (returns ids & blob refs)
# --------------------------------------------------------------------------------------
def upload_keyframe_images(
    keyframes: List[Dict[str, Any]],
    video_id: str,
    cluster_id: str,
    camera_id: str,
    config_path: str | None = None,
    upload_images: bool = True,
) -> Dict[str, Any]:
    """Upload raw keyframe image files to Azure Blob under <prefix>/<cluster>/<camera>/keyframes/.

    Each input keyframe dict should contain at minimum 'buffer' (bytes-like) and optionally 'timestamp'.
    A legacy 'file' entry (local path) is still supported for backward compatibility, but no longer required.
    Returns structure containing generated keyframe ids and blob metadata.
    """
    if not keyframes:
        return {"uploaded": False, "reason": "No keyframes provided", "video_id": video_id, "keyframes": []}

    # Prefer explicit path -> images_config.yml -> legacy config.yml
    default_img_cfg = os.path.join(os.path.dirname(__file__), 'images_config.yml')
    fallback_cfg = os.path.join(os.path.dirname(__file__), 'config.yml')
    chosen = config_path or (default_img_cfg if os.path.isfile(default_img_cfg) else fallback_cfg)
    cfg = load_blob_config(chosen)
    cluster_segment = _sanitize_segment('cluster_id', cluster_id)
    camera_segment = _sanitize_segment('camera_id', camera_id)
    client = _get_client(cfg)
    container_client = client.get_container_client(cfg['container_name'])
    try:
        container_client.create_container()
    except Exception:
        pass  # container may already exist

    uploaded_items: List[Dict[str, Any]] = []
    total_bytes = 0
    for kf in keyframes:
        local_path = kf.get('file')
        has_local_file = bool(local_path) and os.path.isfile(local_path)
        buffer_data = _coerce_buffer(kf.get('buffer'))
        if not has_local_file and buffer_data is None:
            # Skip entries without an accessible file or buffer
            continue
        kf_id = uuid.uuid4().hex
        ext_source = kf.get('extension') or (pathlib.Path(local_path).suffix if local_path else None)
        if (not ext_source or not str(ext_source).strip()) and kf.get('content_type'):
            guessed = mimetypes.guess_extension(str(kf['content_type']).split(';')[0])
            ext_source = guessed or ext_source
        ext = (ext_source or '.jpg')
        if not ext.startswith('.'):
            ext = f".{ext}"
        ext = ext.lower()
        base_path = _compose_path((cfg.get('folder_prefix'), cluster_segment, camera_segment, 'keyframes'))
        blob_name = _compose_path((base_path, f"{kf_id}{ext}"))
        content_type = kf.get('content_type')
        if not content_type and has_local_file and isinstance(local_path, str):
            content_type = mimetypes.guess_type(local_path)[0]
        content_type = content_type or 'image/jpeg'
        if upload_images:
            if has_local_file:
                blob_key, sz = _upload_single_image(
                    container_client,
                    blob_name,
                    local_path=local_path,
                    content_type=content_type,
                )
            else:
                blob_key, sz = _upload_single_image(
                    container_client,
                    blob_name,
                    data=buffer_data,
                    content_type=content_type,
                )
        else:
            blob_key, sz = blob_name, 0
        total_bytes += sz
        uploaded_items.append({
            'id': kf_id,
            'blob_name': blob_key,
            'size_bytes': sz,
            'timestamp': kf.get('timestamp'),
            'video_id': video_id,
            'cluster_id': cluster_segment,
            'camera_id': camera_segment,
            'content_type': content_type,
            'stage': kf.get('stage'),
        })

    return {
        'uploaded': True,
        'video_id': video_id,
        'cluster_id': cluster_segment,
        'camera_id': camera_segment,
        'count': len(uploaded_items),
        'total_image_bytes': total_bytes,
        'keyframes': uploaded_items,
        'container': cfg['container_name'],
        'prefix': cfg['folder_prefix'],
    }

# --------------------------------------------------------------------------------------
# Function 2: Upload ONLY metadata + embeddings JSON (expects ids already assigned)
# --------------------------------------------------------------------------------------
_DEFAULT_METADATA_ENDPOINT = os.environ.get(
    'VIDEO_METADATA_ENDPOINT',
    'https://insights-backend-p32b.onrender.com/api/videos',
)


def _parse_iso_timestamp(value: Optional[str]) -> Optional[datetime.datetime]:
    if not value:
        return None
    try:
        return datetime.datetime.fromisoformat(value.replace('Z', '+00:00'))
    except Exception:
        return None


def _resolve_capture_time(base: Optional[datetime.datetime], offset_seconds: Optional[float]) -> Optional[str]:
    if base is None and offset_seconds is None:
        return None
    if base is None:
        base = datetime.datetime.now(datetime.timezone.utc)
    if offset_seconds is None:
        return base.isoformat().replace('+00:00', 'Z')
    try:
        delta = datetime.timedelta(seconds=float(offset_seconds))
        return (base + delta).isoformat().replace('+00:00', 'Z')
    except Exception:
        return base.isoformat().replace('+00:00', 'Z')


def upload_keyframe_metadata(
    keyframe_embeddings: List[Dict[str, Any]],
    video_id: str,
    cluster_id: str,
    camera_id: str,
    extra_metadata: Dict[str, Any] | None = None,
    *,
    image_upload_result: Dict[str, Any] | None = None,
    metadata_endpoint: str | None = None,
    timeout: float | int | None = None,
) -> Dict[str, Any]:
    """Post aggregated per-video keyframe metadata to the external insights API."""
    if not keyframe_embeddings:
        return {"uploaded": False, "reason": "No keyframe embeddings provided"}

    missing_ids = [i for i, kf in enumerate(keyframe_embeddings) if not kf.get('id')]
    if missing_ids:
        raise ValueError(f"Keyframe entries missing id at indices: {missing_ids[:5]}{'...' if len(missing_ids) > 5 else ''}")

    endpoint = metadata_endpoint or _DEFAULT_METADATA_ENDPOINT
    if not endpoint:
        raise RuntimeError("Metadata endpoint not configured. Set VIDEO_METADATA_ENDPOINT env or pass metadata_endpoint explicitly.")

    extra_meta_dict: Dict[str, Any] = copy.deepcopy(extra_metadata) if extra_metadata else {}
    capture_base_iso = extra_meta_dict.pop('capture_start_iso', None)
    capture_base = _parse_iso_timestamp(capture_base_iso)
    defaults = extra_meta_dict.pop('defaults', {}) if isinstance(extra_meta_dict, dict) else {}

    total_bytes = 0
    if image_upload_result:
        total_bytes = image_upload_result.get('total_image_bytes') or image_upload_result.get('totalBytes') or 0
    if not total_bytes:
        total_bytes = sum(int((kf.get('image') or {}).get('size_bytes') or 0) for kf in keyframe_embeddings)

    keyframes_payload: List[Dict[str, Any]] = []
    for kf in keyframe_embeddings:
        image_block = kf.get('image') or {}
        timestamp_seconds = kf.get('timestamp')
        captured_at = _resolve_capture_time(capture_base, timestamp_seconds)
        analysis_density = kf.get('crowd_density') or defaults.get('crowd_density')
        analysis_behaviour = kf.get('crowd_behaviour') or defaults.get('crowd_behaviour')
        entry = {
            "id": kf.get('id'),
            "blobName": image_block.get('blob_name'),
            "contentType": image_block.get('content_type'),
            "sizeBytes": image_block.get('size_bytes'),
            "timestamp": timestamp_seconds,
            "capturedAt": captured_at,
            "embeddings": kf.get('embedding'),
            "embeddingModel": kf.get('embedding_model'),
            "embeddingDim": kf.get('embedding_dim') or len(kf.get('embedding', []) or []),
            "stage": kf.get('stage'),
            "score": kf.get('score'),
            "objectsDetected": kf.get('objects') or defaults.get('objects'),
            "lighting": kf.get('lighting') or defaults.get('lighting'),
            "anomalies": kf.get('anomalies') or defaults.get('anomalies'),
            "events": kf.get('events') or defaults.get('events'),
            "crowdDensity": analysis_density,
            "crowdBehaviour": analysis_behaviour,
            "extra": kf.get('extra') or {},
        }
        if entry["extra"] == {}:
            entry.pop("extra")
        if analysis_density is None and analysis_behaviour is None:
            entry.pop("crowdDensity")
            entry.pop("crowdBehaviour")
        keyframes_payload.append(entry)

    payload: Dict[str, Any] = {
        "camId": camera_id,
        "images": {
            "uploaded": True,
            "count": len(keyframes_payload),
            "totalBytes": total_bytes,
            "keyFrames": keyframes_payload,
        },
    }
    if video_id:
        payload["videoId"] = video_id
    if cluster_id:
        payload["clusterId"] = cluster_id
    if extra_meta_dict:
        payload["metadata"] = extra_meta_dict

    effective_timeout: float | int = timeout if timeout is not None else 120
    try:
        response = requests.post(endpoint, json=payload, timeout=effective_timeout)
    except requests.exceptions.Timeout as exc:
        raise MetadataUploadTimeout(endpoint, effective_timeout, len(keyframes_payload)) from exc
    try:
        response.raise_for_status()
    except Exception as exc:
        try:
            error_body = response.json()
        except Exception:
            error_body = response.text
        raise RuntimeError(
            f"Failed to post metadata to {endpoint}: {exc}. Response body: {error_body}"
        ) from exc

    response_body: Any
    try:
        response_body = response.json()
    except Exception:
        response_body = response.text

    return {
        "uploaded": True,
        "endpoint": endpoint,
        "status_code": response.status_code,
        "response": response_body,
    }

def upload_keyframe_bundle(
    keyframe_embeddings: List[Dict[str, Any]],
    video_id: str,
    cluster_id: str,
    camera_id: str,
    extra_metadata: Dict[str, Any] | None = None,
    config_path: str | None = None,
    upload_images: bool = True,
    metadata_timeout: float | int | None = None,
) -> Dict[str, Any]:
    """Backward-compatible single-call convenience.

    1. Upload images (assign ids)
    2. Merge embedding data + stage + image metadata
    3. Upload metadata bundle JSON
    """
    if not keyframe_embeddings:
        return {"uploaded": False, "reason": "No keyframe embeddings provided"}

    # Step 1: upload images
    image_res = upload_keyframe_images(
        keyframe_embeddings,
        video_id,
        cluster_id=cluster_id,
        camera_id=camera_id,
        config_path=config_path,
        upload_images=upload_images,
    )
    # Build lookup by timestamp for alignment (best-effort) else fall back sequential pairing
    by_ts = {k['timestamp']: k for k in image_res['keyframes'] if k.get('timestamp') is not None}
    seq_iter = iter(image_res['keyframes'])
    enriched: List[Dict[str, Any]] = []
    for kf in keyframe_embeddings:
        match = by_ts.get(kf.get('timestamp')) if kf.get('timestamp') in by_ts else None
        if match is None:
            try:
                match = next(seq_iter)
            except StopIteration:
                match = {'id': uuid.uuid4().hex, 'blob_name': None, 'size_bytes': 0, 'timestamp': kf.get('timestamp')}
        enriched.append({
            'id': match['id'],
            'timestamp': kf.get('timestamp'),
            'stage': kf.get('stage') or match.get('stage'),
            'embedding': kf.get('embedding'),
            'embedding_model': kf.get('embedding_model'),
            'embedding_dim': kf.get('embedding_dim') or len(kf.get('embedding', []) or []),
            'score': kf.get('score'),
            'image': {
                'blob_name': match.get('blob_name'),
                'size_bytes': match.get('size_bytes'),
                'content_type': match.get('content_type') or kf.get('content_type'),
            },
        })

    # Step 2: upload metadata JSON
    meta_res = upload_keyframe_metadata(
        enriched,
        video_id=video_id,
        cluster_id=cluster_id,
        camera_id=camera_id,
        extra_metadata=extra_metadata,
        image_upload_result=image_res,
        timeout=metadata_timeout,
    )

    return {
        'uploaded': True,
        'video_id': video_id,
        'cluster_id': cluster_id,
        'camera_id': camera_id,
        'images': image_res,
        'metadata': meta_res,
    }


def _delete_with_prefix(container_client, prefix: str) -> int:
    deleted = 0
    for blob in container_client.list_blobs(name_starts_with=prefix):
        container_client.delete_blob(blob.name)
        deleted += 1
    return deleted


def _get_container_client(config_path: str | None = None):
    default_cfg = os.path.join(os.path.dirname(__file__), 'config.yml')
    cfg_path = config_path or default_cfg
    cfg = load_blob_config(cfg_path)
    client = _get_client(cfg)
    container_client = client.get_container_client(cfg['container_name'])
    try:
        container_client.create_container()
    except Exception:
        pass
    return cfg, container_client


def flush_cluster(cluster_id: str, config_path: str | None = None) -> Dict[str, Any]:
    cfg, container_client = _get_container_client(config_path)
    cluster_segment = _sanitize_segment('cluster_id', cluster_id)
    prefix = _compose_path((cfg.get('folder_prefix'), cluster_segment))
    deleted = _delete_with_prefix(container_client, prefix)
    return {'container': cfg['container_name'], 'deleted': deleted, 'prefix': prefix}


def flush_camera(cluster_id: str, camera_id: str, config_path: str | None = None) -> Dict[str, Any]:
    cfg, container_client = _get_container_client(config_path)
    cluster_segment = _sanitize_segment('cluster_id', cluster_id)
    camera_segment = _sanitize_segment('camera_id', camera_id)
    prefix = _compose_path((cfg.get('folder_prefix'), cluster_segment, camera_segment))
    deleted = _delete_with_prefix(container_client, prefix)
    return {'container': cfg['container_name'], 'deleted': deleted, 'prefix': prefix}


def delete_keyframe_assets(cluster_id: str, camera_id: str, keyframe_id: str, config_path: str | None = None) -> Dict[str, Any]:
    cfg, container_client = _get_container_client(config_path)
    cluster_segment = _sanitize_segment('cluster_id', cluster_id)
    camera_segment = _sanitize_segment('camera_id', camera_id)
    keyframe_segment = _sanitize_segment('keyframe_id', keyframe_id)

    keyframe_base = _compose_path((cfg.get('folder_prefix'), cluster_segment, camera_segment))
    image_prefix = _compose_path((keyframe_base, 'keyframes', keyframe_segment))
    json_blob = _compose_path((keyframe_base, 'json', f"{keyframe_segment}.json"))

    image_blobs = list(container_client.list_blobs(name_starts_with=image_prefix))
    attempted = [blob.name for blob in image_blobs]
    missing: List[str] = []
    deleted = 0

    for blob in image_blobs:
        try:
            container_client.delete_blob(blob.name)
            deleted += 1
        except Exception:  # pragma: no cover
            missing.append(blob.name)

    attempted.append(json_blob)
    try:
        container_client.delete_blob(json_blob)
        deleted += 1
    except Exception:  # pragma: no cover
        missing.append(json_blob)

    return {
        'container': cfg['container_name'],
        'deleted': deleted,
        'attempted': attempted,
        'missing': missing,
    }

__all__ = [
    "upload_keyframe_images",
    "upload_keyframe_metadata",
    "upload_keyframe_bundle",
    "flush_cluster",
    "flush_camera",
    "delete_keyframe_assets",
]
