from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Dict, List, TypedDict

import pytest
from fastapi.testclient import TestClient

from src.main import app
from src.preprocessing import router as preprocessing_router
from src.azure_blob import uploader as azure_uploader
from src.preprocessing.scoring import compute_video_score


class ClientHarness(TypedDict):
    client: TestClient
    video_path: str
    uploads: Dict[str, Any]
    metrics: Dict[str, int]
    score_summary: Dict[str, Any]
    frame_scores: List[Dict[str, Any]]


@pytest.fixture(autouse=True)
def clear_processing_cache():
    preprocessing_router._PROCESSING_CACHE.clear()
    preprocessing_router._PROCESSING_ALIASES.clear()
    yield
    preprocessing_router._PROCESSING_CACHE.clear()
    preprocessing_router._PROCESSING_ALIASES.clear()


@pytest.fixture()
def test_client(monkeypatch, tmp_path: Path) -> ClientHarness:
    base_dir = tmp_path.resolve()
    sample_video_path = base_dir / "sample.mp4"

    sample_video_path.write_bytes(b"VID")

    keyframe_buffers = [b"\xff\xd8primary\xff\xd9", b"\xff\xd8secondary\xff\xd9"]

    frame_metrics = [
        {"timestamp": 0.0, "motion": 2000.0, "adaptive_high": 1500.0, "adaptive_low": 1200.0, "frame_index": 1},
        {"timestamp": 1.0, "motion": 2300.0, "adaptive_high": 1500.0, "adaptive_low": 1200.0, "frame_index": 2},
        {"timestamp": 2.0, "motion": 1200.0, "adaptive_high": 1400.0, "adaptive_low": 1100.0, "frame_index": 3},
    ]
    score_summary = compute_video_score(frame_metrics)

    metrics: Dict[str, int] = {"extract": 0, "embed": 0}

    def fake_extract(path: str) -> List[Dict[str, Any]]:
        metrics["extract"] += 1
        assert path == str(sample_video_path)
        return [
            {
                "timestamp": 0.0,
                "buffer": keyframe_buffers[0],
                "content_type": "image/jpeg",
                "stage": "primary",
                "frame_index": 1,
            },
            {
                "timestamp": 1.0,
                "buffer": keyframe_buffers[1],
                "content_type": "image/jpeg",
                "stage": "secondary",
                "frame_index": 2,
            },
        ]

    monkeypatch.setattr(preprocessing_router, "extract_keyframes", fake_extract)
    monkeypatch.setattr(preprocessing_router, "get_pipeline_context", lambda path: {
        "frame_metrics": frame_metrics,
        "score_summary": score_summary,
    })
    monkeypatch.setattr(preprocessing_router.os.path, "isdir", lambda _: True)
    monkeypatch.setattr(preprocessing_router.os, "listdir", lambda _: ["kf_000ms.jpg", "kf_1000ms.jpg"])

    sample_embeddings = [
        {
            "timestamp": 0.0,
            "embedding": [0.1, 0.2],
            "embedding_model": "test-model",
            "embedding_dim": 2,
            "stage": "primary",
        },
        {
            "timestamp": 1.0,
            "embedding": [0.3, 0.4],
            "embedding_model": "test-model",
            "embedding_dim": 2,
            "stage": "secondary",
        },
    ]

    def fake_generate(keyframes: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        metrics["embed"] += 1
        assert len(keyframes) == len(sample_embeddings)
        assert all("buffer" in kf and kf["buffer"] for kf in keyframes)
        return copy.deepcopy(sample_embeddings)

    monkeypatch.setattr(preprocessing_router, "generate_clip_embeddings", fake_generate)

    uploads: Dict[str, Any] = {}

    def fake_upload(payload, video_id, cluster_id, camera_id, extra_metadata=None):
        assert all(isinstance(entry.get("buffer"), (bytes, bytearray, memoryview)) and entry.get("buffer") for entry in payload)
        uploads["payload"] = payload
        uploads["video_id"] = video_id
        uploads["cluster_id"] = cluster_id
        uploads["camera_id"] = camera_id
        uploads["extra"] = extra_metadata
        return {"uploaded": True, "count": len(payload)}

    monkeypatch.setattr(preprocessing_router, "upload_keyframe_bundle", fake_upload)

    client = TestClient(app)
    return ClientHarness(
        client=client,
        video_path=str(sample_video_path),
        uploads=uploads,
        metrics=metrics,
        score_summary=score_summary,
        frame_scores=score_summary["frame_scores"],
    )


def test_upload_uses_cached_embeddings(test_client: ClientHarness) -> None:
    client = test_client["client"]
    sample_video_path = test_client["video_path"]
    uploads = test_client["uploads"]
    metrics = test_client["metrics"]
    frame_scores = test_client["frame_scores"]

    resp_kf = client.post("/preprocessing/keyframes", json={"video_path": sample_video_path})
    assert resp_kf.status_code == 200
    video_id = resp_kf.json()["video_id"]

    resp_emb = client.post("/preprocessing/embeddings", json={"video_path": sample_video_path})
    assert resp_emb.status_code == 200

    resp_upload = client.post(
        "/preprocessing/upload",
        json={
            "video_id": sample_video_path,
            "cluster_id": "cluster-a",
            "camera_id": "cam-1",
        },
    )
    assert resp_upload.status_code == 200
    payload = resp_upload.json()
    assert payload == {"uploaded": True, "count": 2}

    assert uploads["video_id"] == video_id
    assert uploads["cluster_id"] == "cluster-a"
    assert uploads["camera_id"] == "cam-1"
    assert len(uploads["payload"]) == 2
    assert uploads["payload"][0]["embedding_model"] == "test-model"
    assert uploads["payload"][0]["score"] == pytest.approx(frame_scores[0]["score"])
    assert metrics["extract"] == 1
    assert metrics["embed"] == 1


def test_upload_triggers_processing_when_missing(test_client: ClientHarness) -> None:
    client = test_client["client"]
    uploads = test_client["uploads"]
    metrics = test_client["metrics"]
    sample_video_path = test_client["video_path"]
    frame_scores = test_client["frame_scores"]

    resp_upload = client.post(
        "/preprocessing/upload",
        json={
            "video_path": sample_video_path,
            "cluster_id": "cluster-b",
            "camera_id": "cam-2",
        },
    )
    assert resp_upload.status_code == 200
    payload = resp_upload.json()
    assert payload == {"uploaded": True, "count": 2}

    assert metrics["extract"] == 1
    assert metrics["embed"] == 1
    assert len(uploads["payload"]) == 2
    assert uploads["payload"][0]["embedding_model"] == "test-model"
    assert uploads["payload"][0]["score"] == pytest.approx(frame_scores[0]["score"])


def test_upload_ignores_placeholder_keyframes(test_client: ClientHarness) -> None:
    client = test_client["client"]
    uploads = test_client["uploads"]
    metrics = test_client["metrics"]
    sample_video_path = test_client["video_path"]
    frame_scores = test_client["frame_scores"]

    payload = {
        "video_id": sample_video_path,
        "video_path": sample_video_path,
        "cluster_id": "cluster-c",
        "camera_id": "cam-3",
        "keyframes": [  # extra field should be ignored by the API model
            {"additionalProp1": {}}
        ],
    }

    resp_upload = client.post("/preprocessing/upload", json=payload)
    assert resp_upload.status_code == 200
    assert resp_upload.json() == {"uploaded": True, "count": 2}

    assert metrics["extract"] == 1
    assert metrics["embed"] == 1
    assert uploads["cluster_id"] == "cluster-c"
    assert uploads["camera_id"] == "cam-3"
    assert len(uploads["payload"]) == 2
    assert uploads["payload"][0]["score"] == pytest.approx(frame_scores[0]["score"])


def test_upload_returns_504_on_metadata_timeout(test_client: ClientHarness, monkeypatch) -> None:
    client = test_client["client"]
    sample_video_path = test_client["video_path"]

    def fail_bundle(*_args, **_kwargs):
        raise azure_uploader.MetadataUploadTimeout("https://example/api/videos", timeout=5, attempted_count=2)

    monkeypatch.setattr(preprocessing_router, "upload_keyframe_bundle", fail_bundle)

    resp = client.post(
        "/preprocessing/upload",
        json={
            "video_path": sample_video_path,
            "cluster_id": "cluster-timeout",
            "camera_id": "cam-timeout",
        },
    )

    assert resp.status_code == 504
    detail = resp.json()
    assert "timed out" in detail["detail"]