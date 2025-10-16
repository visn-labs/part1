"""Manual test script for end-to-end preprocessing upload.

Usage (Windows CMD):
    set AZURE_STORAGE_CONNECTION_STRING=...your conn str...
    python -m src.preprocessing.test_upload --video path\to\video.mp4 --video-id demo123

Steps:
 1. Extract keyframes (hybrid pipeline)
 2. Generate CLIP embeddings
 3. Upload images separately (upload_keyframe_images)
 4. Upload metadata/embeddings JSON separately (upload_keyframe_metadata)

This does NOT replace automated tests; it's a convenience runner.
"""
from __future__ import annotations
import argparse, os, pathlib, sys, json
from typing import List, Dict, Any

# Local imports
from .keyframes import extract_keyframes
from .embeddings import generate_clip_embeddings
from ..azure_blob import uploader as _uploader


def _infer_video_id(video_path: str) -> str:
    return pathlib.Path(video_path).stem.replace(' ', '_')


def main():
    parser = argparse.ArgumentParser(description="E2E preprocessing upload test")
    parser.add_argument('--video', required=True, help='Path to MP4 video file')
    parser.add_argument('--video-id', required=False, help='Explicit video id (default: derived from filename)')
    parser.add_argument('--cluster-id', required=True, help='Cluster identifier (folder grouping cameras)')
    parser.add_argument('--camera-id', required=True, help='Camera identifier inside the cluster')
    parser.add_argument('--config-keyframes', required=False, help='Optional keyframe config directory override')
    parser.add_argument('--config-embeddings', required=False, help='Optional embeddings config path (YAML)')
    parser.add_argument('--config-blob', required=False, help='Optional blob config path (YAML)')
    parser.add_argument('--dry-run', action='store_true', help='Run without actually uploading images (metadata still uploads)')
    parser.add_argument('--limit', type=int, default=None, help='Limit number of keyframes for quick test')
    args = parser.parse_args()

    if not os.path.isfile(args.video):
        print(f"[ERROR] Video not found: {args.video}", file=sys.stderr)
        sys.exit(1)

    video_id = args.video_id or _infer_video_id(args.video)
    print(f"[INFO] Video ID: {video_id}")

    # 1. Keyframe extraction
    print('[STEP 1] Extracting keyframes...')
    keyframes = extract_keyframes(args.video, config_dir=args.config_keyframes)
    print(f"[INFO] Extracted {len(keyframes)} keyframes")
    if args.limit:
        keyframes = keyframes[:args.limit]
        print(f"[INFO] Truncated to {len(keyframes)} keyframes (limit)")

    # 2. Embeddings
    print('[STEP 2] Generating embeddings...')
    embeddings = generate_clip_embeddings(keyframes, config_path=args.config_embeddings)
    if not embeddings:
        print('[ERROR] No embeddings generated; aborting', file=sys.stderr)
        sys.exit(2)
    print(f"[INFO] Generated embeddings for {len(embeddings)} keyframes")

    # 3. Upload images separately
    print('[STEP 3] Uploading images...')
    img_res = _uploader.upload_keyframe_images(
        embeddings,
        video_id,
        cluster_id=args.cluster_id,
        camera_id=args.camera_id,
        config_path=args.config_blob,
        upload_images=not args.dry_run,
    )
    print(f"[INFO] Uploaded {img_res['count']} images (bytes={img_res['total_image_bytes']})")

    # Map image ids back into embeddings by timestamp (best-effort)
    by_ts = {k['timestamp']: k for k in img_res['keyframes'] if k.get('timestamp') is not None}
    seq_iter = iter(img_res['keyframes'])
    enriched: List[Dict[str, Any]] = []
    for rec in embeddings:
        match = by_ts.get(rec['timestamp']) if rec['timestamp'] in by_ts else None
        if match is None:
            try:
                match = next(seq_iter)
            except StopIteration:
                match = {'id': 'missing', 'blob_name': None, 'size_bytes': 0}
        enriched.append({
            'id': match['id'],
            'timestamp': rec['timestamp'],
            'stage': rec.get('stage') or match.get('stage'),
            'embedding': rec['embedding'],
            'embedding_model': rec.get('embedding_model'),
            'embedding_dim': rec.get('embedding_dim'),
            'image': {
                'blob_name': match.get('blob_name'),
                'size_bytes': match.get('size_bytes'),
                'content_type': match.get('content_type'),
            }
        })

    # 4. Upload metadata JSON
    print('[STEP 4] Uploading metadata JSON...')
    meta_res = _uploader.upload_keyframe_metadata(
        enriched,
        video_id,
        cluster_id=args.cluster_id,
        camera_id=args.camera_id,
        extra_metadata={'test_script': True},
        image_upload_result=img_res,
    )
    print('[RESULT]')
    print(json.dumps({
        'image_upload': img_res,
        'metadata_upload': meta_res,
    }, indent=2))


if __name__ == '__main__':
    main()
