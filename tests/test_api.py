"""
Tests for the API endpoints.
"""
import pytest
from fastapi.testclient import TestClient

from src.api import app


client = TestClient(app)


class TestSystemEndpoints:
    """Tests for system endpoints."""
    
    def test_health(self):
        """Test health check endpoint."""
        response = client.get("/health")
        assert response.status_code == 200
        assert response.json()["status"] == "ok"
    
    def test_root(self):
        """Test root endpoint."""
        response = client.get("/")
        assert response.status_code == 200
        data = response.json()
        assert data["name"] == "Insights V2 API"
        assert "endpoints" in data
    
    def test_config(self):
        """Test config endpoint."""
        response = client.get("/config")
        assert response.status_code == 200
        data = response.json()
        assert "azure" in data
        assert "phi4" in data
        assert "grid" in data
    
    def test_endpoints_list(self):
        """Test endpoints list."""
        response = client.get("/endpoints")
        assert response.status_code == 200
        data = response.json()
        assert "video_processing" in data
        assert "analysis" in data
        assert "system" in data


class TestVideoEndpoints:
    """Tests for video processing endpoints."""
    
    def test_video_not_found(self):
        """Test status for non-existent video."""
        response = client.get("/video/nonexistent_123/status")
        assert response.status_code == 200
        data = response.json()
        assert data["exists"] == False
    
    def test_process_video_file_not_found(self):
        """Test processing non-existent video file."""
        response = client.post("/video/process", json={
            "video_path": "/nonexistent/video.mp4"
        })
        assert response.status_code == 400
        assert "not found" in response.json()["detail"].lower()
    
    def test_keyframes_video_not_found(self):
        """Test keyframes for non-existent video."""
        response = client.get("/video/nonexistent_123/keyframes")
        assert response.status_code == 404
    
    def test_grids_video_not_found(self):
        """Test grids for non-existent video."""
        response = client.get("/video/nonexistent_123/grids")
        assert response.status_code == 404


class TestAnalysisEndpoints:
    """Tests for analysis endpoints."""
    
    def test_summarize_video_not_found(self):
        """Test summarize for non-existent video."""
        response = client.post("/video/nonexistent_123/summarize", json={})
        assert response.status_code == 404
    
    def test_reason_video_not_found(self):
        """Test reason for non-existent video."""
        response = client.post("/video/nonexistent_123/reason", json={
            "question": "What is happening?"
        })
        assert response.status_code == 404
    
    def test_metadata_video_not_found(self):
        """Test metadata for non-existent video."""
        response = client.post("/video/nonexistent_123/metadata", json={})
        assert response.status_code == 404
