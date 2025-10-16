from __future__ import annotations

import pathlib
from typing import Any, Dict, List

import pytest

from src.azure_blob import uploader


class DummyContainerClient:
    def __init__(self):
        self.upload_calls: List[Dict[str, Any]] = []
        self.deleted: List[str] = []
        self._blobs: List[Any] = []

    def upload_blob(self, name: str, data: bytes, overwrite: bool = False, content_settings=None):
        self.upload_calls.append({
            'name': name,
            'data': data,
            'overwrite': overwrite,
            'content_settings': content_settings,
        })

    def create_container(self):
        return None

    def list_blobs(self, name_starts_with: str | None = None):
        if name_starts_with is None:
            return iter(self._blobs)
        return (blob for blob in self._blobs if blob.name.startswith(name_starts_with))

    def delete_blob(self, name: str):
        self.deleted.append(name)

    def seed_blob(self, name: str):
        class Blob:
            def __init__(self, blob_name: str):
                self.name = blob_name
        blob = Blob(name)
        self._blobs.append(blob)
        return blob


class DummyBlobServiceClient:
    def __init__(self, container: DummyContainerClient):
        self.container = container

    def get_container_client(self, container_name: str):
        return self.container


@pytest.fixture()
def dummy_config(tmp_path: pathlib.Path):
    cfg_path = tmp_path / "cfg.yml"
    cfg_path.write_text(
        """
connection_string: DefaultEndpointsProtocol=https;AccountName=test;AccountKey=faketest==;EndpointSuffix=core.windows.net
container_name: test-container
folder_prefix: datasets
""".strip()
    )
    return cfg_path


@pytest.fixture()
def patch_client(monkeypatch, dummy_config):
    container = DummyContainerClient()
    client = DummyBlobServiceClient(container)

    def fake_get_client(cfg):
        return client

    monkeypatch.setattr(uploader, "_get_client", fake_get_client)
    return container


def test_upload_keyframe_images_path(tmp_path: pathlib.Path, dummy_config, patch_client):
    frame_path = tmp_path / "frame.jpg"
    frame_path.write_bytes(b"fake-image")

    res = uploader.upload_keyframe_images(
        keyframes=[{'file': str(frame_path), 'timestamp': 1.23}],
        video_id="vid-123",
        cluster_id="cluster_a",
        camera_id="cam-7",
        config_path=str(dummy_config),
    )

    assert res['cluster_id'] == "cluster_a"
    assert res['camera_id'] == "cam-7"
    assert res['count'] == 1
    blob_path = res['keyframes'][0]['blob_name']
    assert blob_path.startswith("datasets/cluster_a/cam-7/keyframes/")
    assert blob_path.endswith('.jpg')

    upload_call = patch_client.upload_calls[0]
    assert upload_call['name'] == blob_path
    assert upload_call['overwrite'] is True


def test_upload_keyframe_images_buffer(dummy_config, patch_client):
    sample_bytes = b"\xff\xd8\xff\xd9"

    res = uploader.upload_keyframe_images(
        keyframes=[{
            'buffer': sample_bytes,
            'timestamp': 2.5,
            'content_type': 'image/png',
            'stage': 'primary',
        }],
        video_id="vid-456",
        cluster_id="cluster_b",
        camera_id="cam-8",
        config_path=str(dummy_config),
    )

    assert res['count'] == 1
    rec = res['keyframes'][0]
    assert rec['timestamp'] == 2.5
    assert rec['content_type'] == 'image/png'
    assert rec['stage'] == 'primary'
    assert rec['blob_name'].startswith("datasets/cluster_b/cam-8/keyframes/")
    uploaded = patch_client.upload_calls[-1]
    assert uploaded['content_settings'].content_type == 'image/png'
    assert uploaded['data'] == sample_bytes


def test_upload_keyframe_metadata_posts_payload(monkeypatch):
    metadata = [
        {
            'id': 'kf1',
            'timestamp': 0.0,
            'embedding': [0.1, 0.2],
            'embedding_model': 'clip',
            'embedding_dim': 2,
            'image': {'blob_name': 'datasets/cluster/cam/keyframes/kf1.jpg', 'size_bytes': 10},
        },
        {
            'id': 'kf2',
            'timestamp': 1.0,
            'embedding': [0.3, 0.4],
            'embedding_model': 'clip',
            'embedding_dim': 2,
            'image': {'blob_name': 'datasets/cluster/cam/keyframes/kf2.jpg', 'size_bytes': 10},
        },
    ]

    captured: Dict[str, Any] = {}

    class DummyResponse:
        def __init__(self):
            self.status_code = 201

        def raise_for_status(self):
            return None

        def json(self):
            return {"ok": True}

    def fake_post(url, *, json=None, timeout=None):
        captured['url'] = url
        captured['json'] = json
        captured['timeout'] = timeout
        return DummyResponse()

    monkeypatch.setattr(uploader.requests, "post", fake_post)

    res = uploader.upload_keyframe_metadata(
        metadata,
        video_id="vid-123",
        cluster_id="cluster",
        camera_id="cam",
        extra_metadata={'source': 'unit-test', 'capture_start_iso': '2024-01-01T00:00:00Z'},
        image_upload_result={'total_image_bytes': 20},
    )

    assert res['uploaded'] is True
    assert res['status_code'] == 201
    assert captured['url'].startswith('https://')
    payload = captured['json']
    assert payload['videoId'] == "vid-123"
    assert payload['clusterId'] == "cluster"
    assert payload['camId'] == "cam"
    assert payload['images']['count'] == 2
    assert payload['images']['totalBytes'] == 20
    assert payload['images']['keyFrames'][0]['capturedAt'].startswith('2024-01-01')
    assert payload['images']['keyFrames'][0]['blobName'] == 'datasets/cluster/cam/keyframes/kf1.jpg'
    assert payload['images']['keyFrames'][0]['timestamp'] == 0.0
    assert payload['images']['keyFrames'][0]['embeddings'] == [0.1, 0.2]
    assert 'score' in payload['images']['keyFrames'][0]
    # extra metadata should surface under metadata key
    assert payload['metadata'] == {'source': 'unit-test'}


def test_upload_keyframe_metadata_timeout(monkeypatch):
    metadata = [
        {
            'id': 'kf1',
            'timestamp': 0.0,
            'embedding': [0.1],
            'embedding_model': 'clip',
            'embedding_dim': 1,
            'image': {'blob_name': 'datasets/cluster/cam/keyframes/kf1.jpg', 'size_bytes': 10},
        }
    ]

    from requests.exceptions import Timeout

    def fake_post(*_args, **_kwargs):
        raise Timeout('timed out')

    monkeypatch.setattr(uploader.requests, "post", fake_post)

    with pytest.raises(uploader.MetadataUploadTimeout) as excinfo:
        uploader.upload_keyframe_metadata(
            metadata,
            video_id="vid-123",
            cluster_id="cluster",
            camera_id="cam",
            timeout=1,
        )

    assert excinfo.value.timeout == 1
    assert excinfo.value.attempted_count == 1


def test_delete_keyframe_assets_targets_expected_blobs(dummy_config, patch_client):
    container: DummyContainerClient = patch_client
    container.seed_blob("datasets/site-a/cam-2/keyframes/kframe123.jpg")
    container.seed_blob("datasets/site-a/cam-2/keyframes/kframe123.png")
    container.seed_blob("datasets/site-a/cam-2/json/other.json")

    res = uploader.delete_keyframe_assets(
        cluster_id="site-a",
        camera_id="cam-2",
        keyframe_id="kframe123",
        config_path=str(dummy_config),
    )

    assert res['deleted'] >= 1
    # json target should always be attempted
    assert any(name.endswith("kframe123.json") for name in res['attempted'])
#  End Patch