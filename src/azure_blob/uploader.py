from __future__ import annotations
import os, json, datetime, uuid, mimetypes, pathlib
from typing import List, Dict, Any, Tuple
import yaml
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


def _upload_single_image(container_client, local_path: str, blob_path: str) -> Tuple[str, int]:
    """Upload one image file and return (blob_name, size_bytes)."""
    with open(local_path, 'rb') as f:
        data = f.read()
    size = len(data)
    mime, _ = mimetypes.guess_type(local_path)
    container_client.upload_blob(
        name=blob_path,
        data=data,
        overwrite=True,
        content_settings=ContentSettings(content_type=mime or 'image/jpeg')
    )
    return blob_path, size

# --------------------------------------------------------------------------------------
# Function 1: Upload ONLY keyframe images (returns ids & blob refs)
# --------------------------------------------------------------------------------------
def upload_keyframe_images(
    keyframes: List[Dict[str, Any]],
    video_id: str,
    config_path: str | None = None,
    upload_images: bool = True,
) -> Dict[str, Any]:
    """Upload raw keyframe image files to Azure Blob under <prefix>/<video_id>/images/.

    Each input keyframe dict should contain at minimum 'file' (local path) and optionally 'timestamp'.
    Returns structure containing generated keyframe ids and blob metadata.
    """
    if not keyframes:
        return {"uploaded": False, "reason": "No keyframes provided", "video_id": video_id, "keyframes": []}

    # Prefer explicit path -> images_config.yml -> legacy config.yml
    default_img_cfg = os.path.join(os.path.dirname(__file__), 'images_config.yml')
    fallback_cfg = os.path.join(os.path.dirname(__file__), 'config.yml')
    chosen = config_path or (default_img_cfg if os.path.isfile(default_img_cfg) else fallback_cfg)
    cfg = load_blob_config(chosen)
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
        if not local_path or not os.path.isfile(local_path):
            # Skip invalid path
            continue
        kf_id = uuid.uuid4().hex
        ext = pathlib.Path(local_path).suffix.lower() or '.jpg'
        blob_name = f"{cfg['folder_prefix']}/{video_id}/images/{kf_id}{ext}"
        if upload_images:
            blob_key, sz = _upload_single_image(container_client, local_path, blob_name)
        else:
            blob_key, sz = blob_name, 0
        total_bytes += sz
        uploaded_items.append({
            'id': kf_id,
            'blob_name': blob_key,
            'size_bytes': sz,
            'timestamp': kf.get('timestamp'),
        })

    return {
        'uploaded': True,
        'video_id': video_id,
        'count': len(uploaded_items),
        'total_image_bytes': total_bytes,
        'keyframes': uploaded_items,
        'container': cfg['container_name'],
        'prefix': cfg['folder_prefix'],
    }

# --------------------------------------------------------------------------------------
# Function 2: Upload ONLY metadata + embeddings JSON (expects ids already assigned)
# --------------------------------------------------------------------------------------
def upload_keyframe_metadata(
    keyframe_embeddings: List[Dict[str, Any]],
    video_id: str,
    camera_id: str | None = None,
    extra_metadata: Dict[str, Any] | None = None,
    config_path: str | None = None,
) -> Dict[str, Any]:
    """Upload JSON bundle describing keyframes & embeddings.

    Each entry MUST already contain an 'id'. If any are missing, a ValueError is raised.
    JSON stored at <prefix>/<video_id>/metadata/<uuid>.json
    """
    if not keyframe_embeddings:
        return {"uploaded": False, "reason": "No keyframe embeddings provided"}

    missing_ids = [i for i, kf in enumerate(keyframe_embeddings) if not kf.get('id')]
    if missing_ids:
        raise ValueError(f"Keyframe entries missing id at indices: {missing_ids[:5]}{'...' if len(missing_ids) > 5 else ''}")

    # Prefer explicit path -> metadata_config.yml -> legacy config.yml
    default_meta_cfg = os.path.join(os.path.dirname(__file__), 'metadata_config.yml')
    fallback_cfg = os.path.join(os.path.dirname(__file__), 'config.yml')
    chosen = config_path or (default_meta_cfg if os.path.isfile(default_meta_cfg) else fallback_cfg)
    cfg = load_blob_config(chosen)
    client = _get_client(cfg)
    container_client = client.get_container_client(cfg['container_name'])
    try:
        container_client.create_container()
    except Exception:
        pass

    first = keyframe_embeddings[0]
    emb_dim = len(first.get('embedding', []) or [])
    emb_model = first.get('embedding_model')
    # Sum image bytes if present
    image_bytes = 0
    for kf in keyframe_embeddings:
        img = kf.get('image') or {}
        image_bytes += img.get('size_bytes', 0) or 0

    config_fingerprint = {
        'adaptive': True,  # placeholder for future hash injection
        'container': cfg['container_name'],
        'folder_prefix': cfg['folder_prefix'],
    }
    bundle = {
        'schema_version': '1.0.0',
        'video': {
            'id': video_id,
            'camera_id': camera_id,
        },
        'processing': {
            'processed_at': datetime.datetime.utcnow().isoformat() + 'Z',
            'pipeline': 'hybrid_motion_texture_v1',
            'embedding_model': emb_model,
            'embedding_dim': emb_dim,
        },
        'counts': {
            'keyframes': len(keyframe_embeddings),
            'image_bytes': image_bytes,
        },
        'config_fingerprint': config_fingerprint,
        'keyframes': keyframe_embeddings,
        'extra': extra_metadata or {},
    }
    blob_name = f"{cfg['folder_prefix']}/{video_id}/metadata/{uuid.uuid4().hex}.json"
    data = json.dumps(bundle).encode('utf-8')
    container_client.upload_blob(name=blob_name, data=data)
    return {"uploaded": True, "blob_name": blob_name, "container": cfg['container_name'], "count": len(keyframe_embeddings)}

def upload_keyframe_bundle(
    keyframe_embeddings: List[Dict[str, Any]],
    video_id: str,
    camera_id: str | None = None,
    extra_metadata: Dict[str, Any] | None = None,
    config_path: str | None = None,
    upload_images: bool = True,
) -> Dict[str, Any]:
    """Backward-compatible single-call convenience.

    1. Upload images (assign ids)
    2. Merge embedding data + stage + image metadata
    3. Upload metadata bundle JSON
    """
    if not keyframe_embeddings:
        return {"uploaded": False, "reason": "No keyframe embeddings provided"}

    # Step 1: upload images
    image_res = upload_keyframe_images(keyframe_embeddings, video_id, config_path=config_path, upload_images=upload_images)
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
            'stage': 'texture' if 'texture' in str(kf.get('file','')) else 'color',
            'embedding': kf.get('embedding'),
            'embedding_model': kf.get('embedding_model'),
            'embedding_dim': len(kf.get('embedding', []) or []),
            'image': {
                'blob_name': match.get('blob_name'),
                'size_bytes': match.get('size_bytes'),
            },
        })

    # Step 2: upload metadata JSON
    return upload_keyframe_metadata(
        enriched,
        video_id=video_id,
        camera_id=camera_id,
        extra_metadata=extra_metadata,
        config_path=config_path,
    )

__all__ = [
    "upload_keyframe_images",
    "upload_keyframe_metadata",
    "upload_keyframe_bundle",
]
