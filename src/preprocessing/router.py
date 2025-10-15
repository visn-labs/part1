from __future__ import annotations
import copy
import mimetypes
import os
import pathlib
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from .keyframes import extract_keyframes
from .embeddings import generate_clip_embeddings
from ..azure_blob import (
    upload_keyframe_bundle,
    flush_cluster,
    flush_camera,
    delete_keyframe_assets,
)

router = APIRouter(prefix="/preprocessing", tags=["preprocessing"])


ProcessingRecord = Dict[str, Any]
_PROCESSING_CACHE: Dict[str, ProcessingRecord] = {}
_PROCESSING_ALIASES: Dict[str, str] = {}


def _derive_video_id(video_path: str) -> str:
    return pathlib.Path(video_path).stem.replace(' ', '_')


def _store_record(video_id: str, video_path: str) -> ProcessingRecord:
    record = _PROCESSING_CACHE.setdefault(video_id, {
        'video_id': video_id,
        'video_path': video_path,
        'keyframes': None,
        'embeddings': None,
    })
    record['video_path'] = video_path
    _PROCESSING_ALIASES[video_path] = video_id
    return record


def _resolve_video_id(video_identifier: str) -> Optional[str]:
    if video_identifier in _PROCESSING_CACHE:
        return video_identifier
    return _PROCESSING_ALIASES.get(video_identifier)


def _compose_cached_upload_payload(record: ProcessingRecord, embeddings: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    keyframes = record.get('keyframes') or []
    by_timestamp = {
        kf.get('timestamp'): kf for kf in keyframes if kf.get('timestamp') is not None
    }
    payload: List[Dict[str, Any]] = []
    for index, emb in enumerate(embeddings):
        enriched = copy.deepcopy(emb)
        source = None
        ts = emb.get('timestamp')
        if ts is not None:
            source = by_timestamp.get(ts)
        if source is None and index < len(keyframes):
            source = keyframes[index]
        if source:
            for field in ('file', 'buffer', 'content_type', 'extension'):
                if source.get(field) is not None and not enriched.get(field):
                    enriched[field] = source[field]
        payload.append(enriched)
    return payload


def _fetch_cached_payload(video_identifier: str) -> List[Dict[str, Any]]:
    video_id = _resolve_video_id(video_identifier)
    if not video_id:
        return []
    record = _PROCESSING_CACHE.get(video_id)
    if not record:
        return []
    embeddings = record.get('embeddings') or []
    if not embeddings:
        return []
    return _compose_cached_upload_payload(record, embeddings)


def _ensure_preprocessing(video_path: str) -> ProcessingRecord:
    if not video_path:
        raise HTTPException(status_code=400, detail="video_path is required to generate keyframes and embeddings")

    normalized_path = str(pathlib.Path(video_path).expanduser().resolve())
    video_id = _derive_video_id(video_path)
    record = _store_record(video_id, normalized_path)
    _PROCESSING_ALIASES[video_path] = video_id
    if normalized_path != video_path:
        _PROCESSING_ALIASES[normalized_path] = video_id

    try:
        if not record.get('keyframes'):
            keyframes = extract_keyframes(normalized_path)
            if not keyframes:
                raise HTTPException(status_code=400, detail=f"No keyframes extracted for {normalized_path}")
            _update_cached_keyframes(normalized_path, keyframes)
            record = _PROCESSING_CACHE[video_id]

        if not record.get('embeddings'):
            keyframes_for_embed = record.get('keyframes') or []
            if not keyframes_for_embed:
                raise HTTPException(status_code=400, detail="Keyframes are required to generate embeddings")
            embeddings = generate_clip_embeddings(keyframes_for_embed)
            if not embeddings:
                raise HTTPException(status_code=400, detail="Embedding generation returned no results")
            _update_cached_embeddings(normalized_path, embeddings)
            record = _PROCESSING_CACHE[video_id]

        return record
    except HTTPException:
        raise
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=f"Video file not found: {normalized_path}") from exc
    except Exception as exc:  # pragma: no cover
        raise HTTPException(status_code=500, detail=f"Failed to preprocess video for upload: {exc}") from exc


def _update_cached_embeddings(video_path: str, embeddings: List[Dict[str, Any]]) -> None:
    video_id = _derive_video_id(video_path)
    record = _store_record(video_id, video_path)
    record['embeddings'] = copy.deepcopy(embeddings)


def _update_cached_keyframes(video_path: str, keyframes: List[Dict[str, Any]]) -> str:
    video_id = _derive_video_id(video_path)
    record = _store_record(video_id, video_path)
    previous = record.get('keyframes') or []
    by_timestamp = {
        item.get('timestamp'): item for item in previous if item.get('timestamp') is not None
    }

    def _enrich(entry: Dict[str, Any]) -> Dict[str, Any]:
        base = copy.deepcopy(entry)
        source = None
        ts = base.get('timestamp')
        if ts is not None:
            source = by_timestamp.get(ts)
        if not source and previous:
            match = next((item for item in previous if item.get('file') == base.get('file')), None)
            source = match
        if source:
            merged = copy.deepcopy(source)
            merged.update({k: v for k, v in base.items() if v is not None})
        else:
            merged = base

        file_path = merged.get('file')
        if file_path and os.path.isfile(file_path) and not merged.get('buffer'):
            try:
                with open(file_path, 'rb') as fh:
                    merged['buffer'] = fh.read()
            except OSError:
                merged.setdefault('buffer', None)

        if file_path:
            content_type = mimetypes.guess_type(file_path)[0]
            if content_type:
                merged['content_type'] = content_type
            extension = pathlib.Path(file_path).suffix
            if extension:
                merged['extension'] = extension

        merged.setdefault('content_type', 'image/jpeg')
        merged.setdefault('extension', '.jpg')
        return merged

    record['keyframes'] = [_enrich(kf) for kf in keyframes]
    return video_id

class KeyframeRequest(BaseModel):
    video_path: str = Field(..., description="Local path to MP4")

class EmbeddingRequest(BaseModel):
    video_path: str = Field(..., description="Local path to MP4 (must have been keyframe-extracted)")

class UploadRequest(BaseModel):
    video_id: Optional[str] = Field(default=None, description="Video identifier or path referencing cached preprocessing results")
    video_path: Optional[str] = Field(default=None, description="Local path to the video file (only required the first time a video is uploaded)")
    cluster_id: str = Field(..., description="Identifier for the site/cluster grouping cameras")
    camera_id: str = Field(..., description="Camera identifier inside the cluster")
    extra: Dict[str, Any] | None = Field(default=None, description="Optional extra metadata to merge into bundle.extra")

    class Config:
        extra = "ignore"
        schema_extra = {
            "example": {
                "video_id": r"C:\\videos\\sample.mp4",
                "cluster_id": "cluster-a",
                "camera_id": "cam-1",
            }
        }

@router.post('/keyframes')
def gen_keyframes(req: KeyframeRequest):
    kf = extract_keyframes(req.video_path)
    video_id = _update_cached_keyframes(req.video_path, kf)
    return {"video_path": req.video_path, "video_id": video_id, "count": len(kf), "keyframes": kf}

@router.post('/embeddings')
def gen_embeddings(req: EmbeddingRequest):
    # Reconstruct expected keyframes directory
    video_id = _derive_video_id(req.video_path)
    out_root = 'output_keyframes'
    kf_dir = os.path.join(out_root, video_id)
    if not os.path.isdir(kf_dir):
        raise HTTPException(status_code=400, detail="Keyframes not found. Run /preprocessing/keyframes first.")
    # Gather keyframe files
    files = [os.path.join(kf_dir, f) for f in os.listdir(kf_dir) if f.lower().endswith('.jpg')]
    keyframes = []
    for f in files:
        # naive timestamp parse from filename pattern kf_<ms>ms.jpg
        base = os.path.basename(f)
        try:
            ms = int(base.split('_')[1].replace('ms.jpg',''))
            ts = ms / 1000.0
        except Exception:
            ts = 0.0
        keyframes.append({'timestamp': ts, 'file': f})
    emb = generate_clip_embeddings(keyframes)
    _update_cached_keyframes(req.video_path, keyframes)
    _update_cached_embeddings(req.video_path, emb)
    return {"video_path": req.video_path, "video_id": video_id, "count": len(emb), "embeddings": emb}

@router.post('/upload')
def upload_bundle(req: UploadRequest):
    video_identifier = req.video_id or req.video_path
    if not video_identifier:
        raise HTTPException(status_code=400, detail="Provide at least video_id or video_path")

    cache_video_id = _resolve_video_id(video_identifier)
    record = _PROCESSING_CACHE.get(cache_video_id) if cache_video_id else None

    if not cache_video_id and req.video_path:
        cache_video_id = _resolve_video_id(req.video_path)
        if cache_video_id:
            record = _PROCESSING_CACHE.get(cache_video_id)

    candidate_paths = [
        req.video_path,
        record.get('video_path') if record else None,
        video_identifier,
    ]
    video_path_source = next((p for p in candidate_paths if isinstance(p, str) and p), None)

    needs_processing = (
        record is None
        or not record.get('keyframes')
        or not record.get('embeddings')
    )

    if needs_processing:
        if not video_path_source:
            raise HTTPException(status_code=400, detail="video_path is required to generate missing keyframes and embeddings")
        ensured_record = _ensure_preprocessing(video_path_source)
        record = ensured_record
        cache_video_id = ensured_record['video_id']
        video_identifier = video_identifier or cache_video_id

    if req.video_id and cache_video_id:
        _PROCESSING_ALIASES.setdefault(req.video_id, cache_video_id)
    if req.video_path and cache_video_id:
        _PROCESSING_ALIASES.setdefault(req.video_path, cache_video_id)

    if not record:
        raise HTTPException(status_code=500, detail="Processing record missing after preprocessing")

    keyframe_payload = _compose_cached_upload_payload(record, record.get('embeddings') or [])
    if not keyframe_payload:
        raise HTTPException(status_code=400, detail="Preprocessing completed but produced no embeddings to upload")

    resolved_video_id = cache_video_id or _derive_video_id(video_identifier)

    missing_sources = [
        idx for idx, item in enumerate(keyframe_payload)
        if not item.get('buffer') and not (item.get('file') and os.path.isfile(item['file']))
    ]
    if missing_sources:
        raise HTTPException(
            status_code=400,
            detail=(
                "Keyframe binaries missing for indices "
                + ", ".join(str(i) for i in missing_sources[:5])
                + ("..." if len(missing_sources) > 5 else "")
            ),
        )

    res = upload_keyframe_bundle(
        keyframe_payload,
        resolved_video_id,
        cluster_id=req.cluster_id,
        camera_id=req.camera_id,
        extra_metadata=req.extra,
    )
    return res


@router.delete('/storage/clusters/{cluster_id}')
def api_flush_cluster(cluster_id: str, config_path: str | None = None):
    return flush_cluster(cluster_id, config_path=config_path)


@router.delete('/storage/clusters/{cluster_id}/cameras/{camera_id}')
def api_flush_camera(cluster_id: str, camera_id: str, config_path: str | None = None):
    return flush_camera(cluster_id, camera_id, config_path=config_path)


@router.delete('/storage/clusters/{cluster_id}/cameras/{camera_id}/keyframes/{keyframe_id}')
def api_delete_keyframe(cluster_id: str, camera_id: str, keyframe_id: str, config_path: str | None = None):
    return delete_keyframe_assets(cluster_id, camera_id, keyframe_id, config_path=config_path)
