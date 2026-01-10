"""
Tests for the grid stacker module.
"""
import pytest
import numpy as np

from src.grid_stacker import KeyframeGridStacker, GridStack, create_grid_stacks


def create_test_keyframe(timestamp: float, width: int = 100, height: int = 100) -> dict:
    """Create a test keyframe with random image data."""
    import cv2
    
    # Create random image
    img = np.random.randint(0, 255, (height, width, 3), dtype=np.uint8)
    
    # Encode to JPEG
    _, buffer = cv2.imencode('.jpg', img)
    
    return {
        "timestamp": timestamp,
        "buffer": buffer.tobytes(),
        "content_type": "image/jpeg",
        "frame_index": int(timestamp * 30),
    }


class TestKeyframeGridStacker:
    """Tests for KeyframeGridStacker class."""
    
    def test_init_valid(self):
        """Test valid initialization."""
        stacker = KeyframeGridStacker(n=2, jpeg_quality=90)
        assert stacker.n == 2
        assert stacker.jpeg_quality == 90
    
    def test_init_invalid_n(self):
        """Test invalid grid dimension."""
        with pytest.raises(ValueError):
            KeyframeGridStacker(n=0)
        
        with pytest.raises(ValueError):
            KeyframeGridStacker(n=6)
    
    def test_init_invalid_quality(self):
        """Test invalid JPEG quality."""
        with pytest.raises(ValueError):
            KeyframeGridStacker(n=2, jpeg_quality=0)
        
        with pytest.raises(ValueError):
            KeyframeGridStacker(n=2, jpeg_quality=101)
    
    def test_create_single_grid(self):
        """Test creating a single grid."""
        stacker = KeyframeGridStacker(n=2)
        
        keyframes = [
            create_test_keyframe(0.0),
            create_test_keyframe(1.0),
            create_test_keyframe(2.0),
            create_test_keyframe(3.0),
        ]
        
        grid = stacker.create_grid(keyframes)
        
        assert isinstance(grid, GridStack)
        assert grid.n == 2
        assert grid.frame_count == 4
        assert grid.start_timestamp == 0.0
        assert grid.end_timestamp == 3.0
        assert grid.duration == 3.0
        assert len(grid.image_buffer) > 0
        assert len(grid.base64_data) > 0
    
    def test_create_partial_grid(self):
        """Test creating a grid with fewer frames than capacity."""
        stacker = KeyframeGridStacker(n=2)
        
        keyframes = [
            create_test_keyframe(0.0),
            create_test_keyframe(1.0),
        ]
        
        grid = stacker.create_grid(keyframes)
        
        assert grid.frame_count == 2
        # Grid should still be created with empty cells
    
    def test_create_all_grids(self):
        """Test creating multiple grids from many keyframes."""
        stacker = KeyframeGridStacker(n=2)
        
        # Create 10 keyframes - should result in 3 grids (4+4+2)
        keyframes = [create_test_keyframe(i * 0.5) for i in range(10)]
        
        grids = stacker.create_all_grids(keyframes)
        
        assert len(grids) == 3
        assert grids[0].frame_count == 4
        assert grids[1].frame_count == 4
        assert grids[2].frame_count == 2
    
    def test_empty_keyframes(self):
        """Test handling empty keyframe list."""
        stacker = KeyframeGridStacker(n=2)
        
        grids = stacker.create_all_grids([])
        assert grids == []
    
    def test_get_grid_analysis_prompt(self):
        """Test grid analysis prompt generation."""
        stacker = KeyframeGridStacker(n=2)
        
        keyframes = [create_test_keyframe(i) for i in range(4)]
        grid = stacker.create_grid(keyframes)
        
        prompt = stacker.get_grid_analysis_prompt(grid)
        
        assert "2x2 grid" in prompt
        assert "4 keyframes" in prompt
        assert "temporal order" in prompt.lower()


class TestGridStack:
    """Tests for GridStack dataclass."""
    
    def test_to_dict(self):
        """Test conversion to dictionary."""
        grid = GridStack(
            grid_index=0,
            n=2,
            frame_count=4,
            start_frame_index=0,
            end_frame_index=3,
            start_timestamp=0.0,
            end_timestamp=3.0,
            image_buffer=b"test",
            width=200,
            height=200,
            frame_ids=["f1", "f2", "f3", "f4"],
        )
        
        d = grid.to_dict()
        
        assert d["grid_index"] == 0
        assert d["n"] == 2
        assert d["frame_count"] == 4
        assert d["duration"] == 3.0
    
    def test_duration_property(self):
        """Test duration calculation."""
        grid = GridStack(
            grid_index=0,
            n=2,
            frame_count=4,
            start_frame_index=0,
            end_frame_index=3,
            start_timestamp=5.0,
            end_timestamp=15.0,
            image_buffer=b"test",
        )
        
        assert grid.duration == 10.0


class TestConvenienceFunction:
    """Tests for create_grid_stacks function."""
    
    def test_create_grid_stacks(self):
        """Test convenience function."""
        keyframes = [create_test_keyframe(i) for i in range(8)]
        
        grids = create_grid_stacks(keyframes, n=2, jpeg_quality=85)
        
        assert len(grids) == 2
        assert all(isinstance(g, GridStack) for g in grids)
