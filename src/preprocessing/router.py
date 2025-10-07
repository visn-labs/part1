from __future__ import annotations
from fastapi import APIRouter, UploadFile, File, HTTPException
from pydantic import BaseModel, Field
from typing import List, Dict, Any
import os, tempfile, shutil
from .keyframes import extract_keyframes
from .embeddings import generate_clip_embeddings
from azure_blob import upload_keyframe_bundle

router = APIRouter(prefix="/preprocessing", tags=["preprocessing"])

class KeyframeRequest(BaseModel):
    video_path: str = Field(..., description="Local path to MP4")

class EmbeddingRequest(BaseModel):
    video_path: str = Field(..., description="Local path to MP4 (must have been keyframe-extracted)")

class UploadRequest(BaseModel):
    video_id: str
    camera_id: str | None = None
    keyframes: List[Dict[str, Any]] = Field(..., description="List produced by embedding stage containing timestamp,file,embedding")
    extra: Dict[str, Any] | None = Field(default=None, description="Optional extra metadata to merge into bundle.extra")

@router.post('/keyframes')
def gen_keyframes(req: KeyframeRequest):
    kf = extract_keyframes(req.video_path)
    return {"video_path": req.video_path, "count": len(kf), "keyframes": kf}

@router.post('/embeddings')
def gen_embeddings(req: EmbeddingRequest):
    # Reconstruct expected keyframes directory
    import pathlib
    video_id = pathlib.Path(req.video_path).stem.replace(' ', '_')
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
    return {"video_path": req.video_path, "count": len(emb), "embeddings": emb}

@router.post('/upload')
def upload_bundle(req: UploadRequest):
    if not req.keyframes:
        raise HTTPException(status_code=400, detail="No keyframes provided")
    res = upload_keyframe_bundle(req.keyframes, req.video_id, req.camera_id, req.extra)
    return res
