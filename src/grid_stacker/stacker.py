"""
KeyframeGridStacker - Creates NxN grids of keyframes for temporal-aware analysis.

This module stacks keyframes into grid images without downscaling, preserving
the original resolution of each frame. The grids are arranged in row-major
(left-to-right, top-to-bottom) order to maintain temporal sequence awareness.

KEY FEATURE: Burned-in Metadata
Each frame cell includes burned-in metadata overlay showing:
- Frame ID (e.g., "F01", "F02")
- Timestamp (e.g., "00:01:23.456")
- Camera name (if provided)

This metadata is visible directly in the pixels, allowing the PHI model
to reference specific frames without relying on external context.

Example:
    For n=2 (2x2 grid), 4 keyframes are stacked as:
    +--------+--------+
    | Frame1 | Frame2 |
    +--------+--------+
    | Frame3 | Frame4 |
    +--------+--------+
    
    Where Frame1 is the earliest and Frame4 is the latest in time.
    Each cell has burned-in metadata in the top-left corner.
"""
from __future__ import annotations

import base64
import io
import math
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple, Union

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


@dataclass
class GridStack:
    """Represents a single grid stack of keyframes."""
    
    grid_index: int
    """Sequential index of this grid in the full set."""
    
    n: int
    """Grid dimension (NxN)."""
    
    frame_count: int
    """Number of keyframes in this grid (may be < n*n for last grid)."""
    
    start_frame_index: int
    """Index of first keyframe in original sequence."""
    
    end_frame_index: int
    """Index of last keyframe in original sequence."""
    
    start_timestamp: float
    """Timestamp of first keyframe in seconds."""
    
    end_timestamp: float
    """Timestamp of last keyframe in seconds."""
    
    image_buffer: bytes
    """Encoded grid image bytes (JPEG or PNG)."""
    
    base64_data: str = field(default="", repr=False)
    """Base64-encoded image data for API consumption."""
    
    mime_type: str = "image/jpeg"
    """MIME type of the encoded image (image/jpeg or image/png)."""
    
    width: int = 0
    """Grid image width in pixels."""
    
    height: int = 0
    """Grid image height in pixels."""
    
    frame_ids: List[str] = field(default_factory=list)
    """List of frame IDs included in this grid."""
    
    cell_positions: List[Dict[str, Any]] = field(default_factory=list)
    """Position and metadata for each cell in the grid."""
    
    camera_name: str = ""
    """Camera name burned into frames."""
    
    has_burned_metadata: bool = False
    """Whether this grid has burned-in metadata."""
    
    def __post_init__(self):
        if self.image_buffer and not self.base64_data:
            self.base64_data = base64.b64encode(self.image_buffer).decode("utf-8")
    
    @property
    def duration(self) -> float:
        """Duration covered by this grid in seconds."""
        return self.end_timestamp - self.start_timestamp
    
    @property
    def data_url(self) -> str:
        """Get data URL for embedding in API requests."""
        return f"data:{self.mime_type};base64,{self.base64_data}"
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for API response."""
        return {
            "grid_index": self.grid_index,
            "n": self.n,
            "frame_count": self.frame_count,
            "start_frame_index": self.start_frame_index,
            "end_frame_index": self.end_frame_index,
            "start_timestamp": self.start_timestamp,
            "end_timestamp": self.end_timestamp,
            "duration": self.duration,
            "width": self.width,
            "height": self.height,
            "mime_type": self.mime_type,
            "frame_ids": self.frame_ids,
            "cell_positions": self.cell_positions,
            "camera_name": self.camera_name,
            "has_burned_metadata": self.has_burned_metadata,
        }


@dataclass
class BurnInConfig:
    """Configuration for burned-in metadata overlay."""
    
    enabled: bool = True
    """Whether to burn metadata into frames."""
    
    font_scale: float = 0.8
    """Font scale relative to frame size."""
    
    font_color: Tuple[int, int, int] = (255, 255, 255)
    """RGB color for text (white)."""
    
    bg_color: Tuple[int, int, int, int] = (0, 0, 0, 180)
    """RGBA color for text background (semi-transparent black)."""
    
    position: str = "top-left"
    """Position of overlay: 'top-left', 'top-right', 'bottom-left', 'bottom-right'."""
    
    show_frame_id: bool = True
    """Show frame ID (e.g., F01)."""
    
    show_timestamp: bool = True
    """Show timestamp."""
    
    show_camera: bool = True
    """Show camera name."""
    
    padding: int = 8
    """Padding around text."""
    
    line_spacing: int = 4
    """Spacing between lines."""


class KeyframeGridStacker:
    """
    Creates NxN grids of keyframes without downscaling for PHI model input.
    
    The stacker arranges frames in row-major order (left-to-right, top-to-bottom)
    preserving temporal sequence. Empty cells in the last grid (when frame count
    is not divisible by n*n) are filled with black.
    
    IMPORTANT: No resizing or downscaling is performed. Each keyframe retains
    its original resolution. The grid canvas is sized to fit all frames at
    their maximum dimensions.
    
    BURNED-IN METADATA: Each frame cell includes visible metadata overlay
    (frame ID, timestamp, camera name) directly in the pixels. This allows
    the PHI model to reference specific frames precisely.
    
    Attributes:
        n: Grid dimension (creates NxN grids)
        jpeg_quality: Quality setting for output JPEG (1-100)
        use_png: If True, use PNG format for lossless encoding
        burn_in_config: Configuration for metadata overlay
    """
    
    def __init__(
        self,
        n: int = 2,
        jpeg_quality: int = 95,
        fill_color: Tuple[int, int, int] = (0, 0, 0),
        use_png: bool = False,
        burn_in_config: Optional[BurnInConfig] = None,
    ):
        """
        Initialize the grid stacker.
        
        Args:
            n: Grid dimension (1-5). Creates NxN grids.
            jpeg_quality: JPEG encoding quality (1-100). Use 95+ to minimize compression artifacts.
            fill_color: RGB color for empty cells (default: black).
            use_png: If True, use PNG format for lossless quality (larger files).
            burn_in_config: Configuration for burned-in metadata. If None, uses defaults.
        """
        if not 1 <= n <= 5:
            raise ValueError(f"Grid dimension n must be between 1 and 5, got {n}")
        if not 1 <= jpeg_quality <= 100:
            raise ValueError(f"JPEG quality must be between 1 and 100, got {jpeg_quality}")
        
        self.n = n
        self.jpeg_quality = jpeg_quality
        self.fill_color = fill_color
        self.use_png = use_png
        self.burn_in_config = burn_in_config or BurnInConfig()
    
    def _format_timestamp(self, seconds: float) -> str:
        """
        Format timestamp as HH:MM:SS.mmm string.
        
        Args:
            seconds: Timestamp in seconds.
            
        Returns:
            Formatted timestamp string.
        """
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        secs = seconds % 60
        return f"{hours:02d}:{minutes:02d}:{secs:06.3f}"
    
    def _burn_metadata_into_frame(
        self,
        frame: np.ndarray,
        frame_id: str,
        timestamp: float,
        camera_name: Optional[str] = None,
    ) -> np.ndarray:
        """
        Burn metadata overlay directly into frame pixels.
        
        Args:
            frame: BGR numpy array.
            frame_id: Frame identifier (e.g., "F01").
            timestamp: Timestamp in seconds.
            camera_name: Optional camera name.
            
        Returns:
            Frame with burned-in metadata.
        """
        if not self.burn_in_config.enabled:
            return frame
        
        config = self.burn_in_config
        fh, fw = frame.shape[:2]
        
        # Calculate dynamic font size based on frame dimensions
        base_size = min(fw, fh)
        font_scale = max(0.4, min(1.5, base_size / 800 * config.font_scale))
        thickness = max(1, int(font_scale * 2))
        
        # Prepare text lines
        lines = []
        if config.show_frame_id:
            lines.append(frame_id)
        if config.show_timestamp:
            lines.append(self._format_timestamp(timestamp))
        if config.show_camera and camera_name:
            lines.append(camera_name)
        
        if not lines:
            return frame
        
        # Use OpenCV's default font
        font = cv2.FONT_HERSHEY_SIMPLEX
        
        # Calculate text dimensions
        line_heights = []
        line_widths = []
        for line in lines:
            (text_w, text_h), baseline = cv2.getTextSize(line, font, font_scale, thickness)
            line_heights.append(text_h + baseline)
            line_widths.append(text_w)
        
        total_height = sum(line_heights) + config.line_spacing * (len(lines) - 1)
        max_width = max(line_widths)
        
        # Add padding
        box_width = max_width + config.padding * 2
        box_height = total_height + config.padding * 2
        
        # Determine position
        if config.position == "top-left":
            box_x, box_y = 0, 0
        elif config.position == "top-right":
            box_x, box_y = fw - box_width, 0
        elif config.position == "bottom-left":
            box_x, box_y = 0, fh - box_height
        elif config.position == "bottom-right":
            box_x, box_y = fw - box_width, fh - box_height
        else:
            box_x, box_y = 0, 0
        
        # Create frame copy for modification
        result = frame.copy()
        
        # Draw semi-transparent background using overlay
        overlay = result.copy()
        cv2.rectangle(
            overlay,
            (box_x, box_y),
            (box_x + box_width, box_y + box_height),
            config.bg_color[:3],  # BGR
            -1  # Filled
        )
        alpha = config.bg_color[3] / 255.0
        cv2.addWeighted(overlay, alpha, result, 1 - alpha, 0, result)
        
        # Draw text lines
        y_offset = box_y + config.padding
        for i, line in enumerate(lines):
            text_y = y_offset + line_heights[i] - (line_heights[i] - line_heights[i] // 2)
            cv2.putText(
                result,
                line,
                (box_x + config.padding, text_y),
                font,
                font_scale,
                config.font_color[::-1],  # RGB to BGR
                thickness,
                cv2.LINE_AA
            )
            y_offset += line_heights[i] + config.line_spacing
        
        return result
        self.fill_color = fill_color
        self.use_png = use_png
    
    def _decode_frame(self, frame_data: Union[bytes, np.ndarray, Dict[str, Any]]) -> np.ndarray:
        """
        Decode frame data to numpy array.
        
        Args:
            frame_data: Raw bytes, numpy array, or dict with 'buffer' key.
            
        Returns:
            BGR numpy array.
        """
        if isinstance(frame_data, np.ndarray):
            return frame_data
        
        if isinstance(frame_data, dict):
            buffer = frame_data.get("buffer")
            if buffer is None:
                raise ValueError("Frame dict must contain 'buffer' key")
            frame_data = buffer
        
        if isinstance(frame_data, (bytes, bytearray)):
            nparr = np.frombuffer(frame_data, np.uint8)
            img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            if img is None:
                raise ValueError("Failed to decode image from buffer")
            return img
        
        raise TypeError(f"Unsupported frame data type: {type(frame_data)}")
    
    def _get_max_dimensions(self, frames: List[np.ndarray]) -> Tuple[int, int]:
        """
        Get maximum width and height among all frames.
        
        Args:
            frames: List of decoded frame arrays.
            
        Returns:
            Tuple of (max_width, max_height).
        """
        if not frames:
            return (0, 0)
        
        max_h = max(f.shape[0] for f in frames)
        max_w = max(f.shape[1] for f in frames)
        return (max_w, max_h)
    
    def _place_frame_in_cell(
        self,
        canvas: np.ndarray,
        frame: np.ndarray,
        row: int,
        col: int,
        cell_width: int,
        cell_height: int,
    ) -> Dict[str, Any]:
        """
        Place a frame into a grid cell without scaling.
        
        The frame is centered in the cell if smaller than cell dimensions.
        
        Args:
            canvas: Target canvas to draw on.
            frame: Frame to place.
            row: Row index (0-based).
            col: Column index (0-based).
            cell_width: Width of each cell.
            cell_height: Height of each cell.
            
        Returns:
            Dict with cell position metadata.
        """
        fh, fw = frame.shape[:2]
        
        # Calculate cell top-left corner
        cell_x = col * cell_width
        cell_y = row * cell_height
        
        # Center frame in cell
        offset_x = (cell_width - fw) // 2
        offset_y = (cell_height - fh) // 2
        
        # Place frame
        target_x = cell_x + offset_x
        target_y = cell_y + offset_y
        
        canvas[target_y:target_y + fh, target_x:target_x + fw] = frame
        
        return {
            "row": row,
            "col": col,
            "cell_x": cell_x,
            "cell_y": cell_y,
            "frame_x": target_x,
            "frame_y": target_y,
            "frame_width": fw,
            "frame_height": fh,
        }
    
    def _encode_grid(self, canvas: np.ndarray) -> Tuple[bytes, str]:
        """
        Encode grid canvas to image bytes.
        
        Args:
            canvas: BGR numpy array.
            
        Returns:
            Tuple of (encoded bytes, mime type).
        """
        if self.use_png:
            # PNG for lossless encoding - no quality loss
            success, encoded = cv2.imencode(".png", canvas)
            mime_type = "image/png"
        else:
            # JPEG with high quality (95+ recommended)
            success, encoded = cv2.imencode(
                ".jpg",
                canvas,
                [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_quality]
            )
            mime_type = "image/jpeg"
        
        if not success:
            raise RuntimeError("Failed to encode grid image")
        return encoded.tobytes(), mime_type
    
    def create_grid(
        self,
        keyframes: List[Dict[str, Any]],
        grid_index: int = 0,
        start_global_index: int = 0,
        camera_name: Optional[str] = None,
    ) -> GridStack:
        """
        Create a single NxN grid from keyframes with burned-in metadata.
        
        Args:
            keyframes: List of keyframe dicts (must have 'buffer' and 'timestamp').
            grid_index: Index of this grid in the sequence.
            start_global_index: Global frame index of first frame.
            camera_name: Optional camera name to burn into frames.
            
        Returns:
            GridStack object containing the stacked image with burned metadata.
        """
        if not keyframes:
            raise ValueError("Cannot create grid from empty keyframe list")
        
        n = self.n
        max_frames = n * n
        
        # Decode all frames and apply burn-in metadata
        decoded_frames: List[np.ndarray] = []
        for idx, kf in enumerate(keyframes[:max_frames]):
            frame = self._decode_frame(kf)
            
            # Generate frame ID (F01, F02, etc.)
            frame_id_display = f"F{idx + 1:02d}"
            timestamp = kf.get("timestamp", 0.0)
            
            # Burn metadata into frame
            frame = self._burn_metadata_into_frame(
                frame,
                frame_id=frame_id_display,
                timestamp=timestamp,
                camera_name=camera_name,
            )
            decoded_frames.append(frame)
        
        # Get maximum dimensions for cell size
        max_w, max_h = self._get_max_dimensions(decoded_frames)
        
        # Create canvas
        canvas_width = max_w * n
        canvas_height = max_h * n
        canvas = np.full(
            (canvas_height, canvas_width, 3),
            self.fill_color,
            dtype=np.uint8
        )
        
        # Place frames in grid (row-major order)
        cell_positions: List[Dict[str, Any]] = []
        frame_ids: List[str] = []
        
        for idx, (frame, kf_data) in enumerate(zip(decoded_frames, keyframes[:max_frames])):
            row = idx // n
            col = idx % n
            
            position = self._place_frame_in_cell(
                canvas, frame, row, col, max_w, max_h
            )
            position["frame_index"] = start_global_index + idx
            position["timestamp"] = kf_data.get("timestamp", 0.0)
            position["grid_position"] = idx
            position["burned_frame_id"] = f"F{idx + 1:02d}"  # Track burned ID
            
            frame_id = kf_data.get("id", f"frame_{start_global_index + idx}")
            position["frame_id"] = frame_id
            frame_ids.append(frame_id)
            cell_positions.append(position)
        
        # Encode to image format (JPEG or PNG based on settings)
        image_buffer, mime_type = self._encode_grid(canvas)
        
        # Extract timestamp range
        timestamps = [kf.get("timestamp", 0.0) for kf in keyframes[:max_frames]]
        
        return GridStack(
            grid_index=grid_index,
            n=n,
            frame_count=len(decoded_frames),
            start_frame_index=start_global_index,
            end_frame_index=start_global_index + len(decoded_frames) - 1,
            start_timestamp=min(timestamps),
            end_timestamp=max(timestamps),
            image_buffer=image_buffer,
            mime_type=mime_type,
            width=canvas_width,
            height=canvas_height,
            frame_ids=frame_ids,
            cell_positions=cell_positions,
            camera_name=camera_name or "",
            has_burned_metadata=self.burn_in_config.enabled,
        )
    
    def create_all_grids(
        self,
        keyframes: List[Dict[str, Any]],
        camera_name: Optional[str] = None,
    ) -> List[GridStack]:
        """
        Create all NxN grids from a list of keyframes with burned-in metadata.
        
        Keyframes are split into groups of n*n and each group becomes a grid.
        The last grid may have fewer than n*n frames.
        
        Args:
            keyframes: Full list of keyframes from video.
            camera_name: Optional camera name to burn into all frames.
            
        Returns:
            List of GridStack objects covering all keyframes.
        """
        if not keyframes:
            return []
        
        n = self.n
        frames_per_grid = n * n
        num_grids = math.ceil(len(keyframes) / frames_per_grid)
        
        grids: List[GridStack] = []
        
        for grid_idx in range(num_grids):
            start_idx = grid_idx * frames_per_grid
            end_idx = min(start_idx + frames_per_grid, len(keyframes))
            
            grid_keyframes = keyframes[start_idx:end_idx]
            grid = self.create_grid(
                grid_keyframes,
                grid_index=grid_idx,
                start_global_index=start_idx,
                camera_name=camera_name,
            )
            grids.append(grid)
        
        return grids
    
    def get_grid_analysis_prompt(self, grid: GridStack) -> str:
        """
        Generate analysis prompt for a grid explaining the temporal layout.
        
        For grids with burned-in metadata, the prompt is simplified since
        the model can read frame IDs and timestamps directly from the image.
        
        Args:
            grid: GridStack to generate prompt for.
            
        Returns:
            Prompt text explaining how to analyze the grid.
        """
        n = grid.n
        total_cells = n * n
        
        # Check if metadata is burned in
        if grid.has_burned_metadata:
            # Simplified prompt - model can read metadata from image
            prompt = f"""## GRID IMAGE: {n}×{n} layout with {grid.frame_count} frames

### BURNED-IN METADATA
Each frame cell displays its metadata overlay:
- Frame ID (F01, F02, etc.) - top-left of each cell
- Timestamp (HH:MM:SS.mmm) - visible in each cell
{f'- Camera: {grid.camera_name}' if grid.camera_name else ''}

### LAYOUT
Reading order: Left→Right, Top→Bottom (F01 = top-left, F{grid.frame_count:02d} = bottom-right)

### VIDEO SEGMENT
Duration: {grid.duration:.2f}s (from {grid.start_timestamp:.2f}s to {grid.end_timestamp:.2f}s)

### INSTRUCTIONS
- Reference frames by their visible ID (e.g., "In F03...")
- Use visible timestamps for precise temporal references
- Track objects/people across frames using the burned-in metadata
- This is ONE continuous video - same entity across frames = 1 entity"""
            
            return prompt
        
        # Legacy prompt for grids without burned-in metadata
        # Build visual grid map showing frame numbers
        grid_visual = []
        for row in range(n):
            row_frames = []
            for col in range(n):
                frame_num = row * n + col + 1
                if frame_num <= grid.frame_count:
                    row_frames.append(f"[F{frame_num:02d}]")
                else:
                    row_frames.append("[----]")
            grid_visual.append(" → ".join(row_frames))
        
        visual_map = "\n".join(f"  Row {i+1}: {row}" for i, row in enumerate(grid_visual))
        
        # Build frame timestamp list
        timestamp_lines = []
        for i in range(grid.frame_count):
            row = i // n + 1
            col = i % n + 1
            frame_num = i + 1
            
            if i < len(grid.cell_positions):
                ts = grid.cell_positions[i].get("timestamp", 0.0)
                timestamp_lines.append(f"  Frame {frame_num:02d} (Row {row}, Col {col}): {ts:.2f}s")
        
        timestamps_block = "\n".join(timestamp_lines)
        
        prompt = f"""## GRID IMAGE: {n}×{n} layout with {grid.frame_count} frames from ONE video

### VISUAL FRAME MAP (read left→right, then next row)
{visual_map}

READING ORDER: F01 → F02 → F03 → ... → F{grid.frame_count:02d}
(Top-left = earliest, Bottom-right = latest)

### FRAME TIMESTAMPS
{timestamps_block}

### VIDEO SEGMENT
- Start: {grid.start_timestamp:.2f}s | End: {grid.end_timestamp:.2f}s | Duration: {grid.duration:.2f}s

### REMEMBER
- This is ONE continuous video scene
- Same person appearing in multiple frames = 1 person (not multiple)
- Track movements and changes temporally from Frame 01 to Frame {grid.frame_count:02d}"""
        
        return prompt


def create_grid_stacks(
    keyframes: List[Dict[str, Any]],
    n: int = 2,
    jpeg_quality: int = 90,
    camera_name: Optional[str] = None,
    burn_in_metadata: bool = True,
) -> List[GridStack]:
    """
    Convenience function to create grid stacks from keyframes with burned-in metadata.
    
    Args:
        keyframes: List of keyframe dicts with 'buffer' and 'timestamp'.
        n: Grid dimension (NxN).
        jpeg_quality: JPEG encoding quality.
        camera_name: Optional camera name to burn into frames.
        burn_in_metadata: Whether to burn metadata into frames (default: True).
        
    Returns:
        List of GridStack objects with burned-in metadata.
    """
    burn_config = BurnInConfig(enabled=burn_in_metadata)
    stacker = KeyframeGridStacker(
        n=n,
        jpeg_quality=jpeg_quality,
        burn_in_config=burn_config,
    )
    return stacker.create_all_grids(keyframes, camera_name=camera_name)


__all__ = [
    "KeyframeGridStacker",
    "GridStack",
    "BurnInConfig",
    "create_grid_stacks",
]
