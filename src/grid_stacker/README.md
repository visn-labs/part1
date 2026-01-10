# Grid Stacker Module

The grid stacker module creates NxN grids of keyframes for efficient multi-frame analysis by the PHI-4 multimodal model.

## Overview

Instead of sending individual keyframe images to the model, this module stacks multiple frames into a single grid image. This approach:

1. **Reduces API calls**: Multiple frames in one image
2. **Preserves temporal context**: Frames arranged in time order
3. **Maintains quality**: No downscaling of individual frames
4. **Enables pattern detection**: Model sees frame sequence spatially
5. **Burned-in metadata**: Each frame cell includes Frame ID, timestamp, and camera name

## Burned-In Metadata

Each frame cell in the grid displays visible metadata overlay:

- **Frame ID**: F01, F02, F03, etc.
- **Timestamp**: HH:MM:SS.mmm format
- **Camera Name**: Optional camera identifier

The metadata is rendered with semi-transparent background for readability and is visible to the PHI-4 model during analysis.

**Configuration:**
```python
from src.grid_stacker import KeyframeGridStacker, BurnInConfig

burn_in = BurnInConfig(
    enabled=True,
    show_frame_id=True,
    show_timestamp=True,
    show_camera_name=True,
    font_scale=0.8,
    font_thickness=2
)

stacker = KeyframeGridStacker(n=2, burn_in_config=burn_in)
```

## Grid Layout

Frames are arranged in row-major order (left-to-right, top-to-bottom):

### 2x2 Grid (n=2)
```
+--------+--------+
|   T=1  |   T=2  |
+--------+--------+
|   T=3  |   T=4  |
+--------+--------+
```

### 3x3 Grid (n=3)
```
+--------+--------+--------+
|   T=1  |   T=2  |   T=3  |
+--------+--------+--------+
|   T=4  |   T=5  |   T=6  |
+--------+--------+--------+
|   T=7  |   T=8  |   T=9  |
+--------+--------+--------+
```

Where T=1 is the earliest timestamp and increases sequentially.

## Usage

```python
from src.grid_stacker import KeyframeGridStacker, create_grid_stacks

# Create stacker
stacker = KeyframeGridStacker(n=2, jpeg_quality=90)

# Create grids from keyframes
grids = stacker.create_all_grids(keyframes)

# Or use convenience function
grids = create_grid_stacks(keyframes, n=2)

# Access grid data
for grid in grids:
    print(f"Grid {grid.grid_index}:")
    print(f"  Frames: {grid.frame_count}")
    print(f"  Time: {grid.start_timestamp}s - {grid.end_timestamp}s")
    print(f"  Size: {grid.width}x{grid.height}")
    
    # Get base64 for API
    image_data = grid.base64_data
    
    # Get analysis prompt
    prompt = stacker.get_grid_analysis_prompt(grid)
```

## GridStack Properties

| Property | Type | Description |
|----------|------|-------------|
| `grid_index` | int | Sequential index of this grid |
| `n` | int | Grid dimension (NxN) |
| `frame_count` | int | Number of frames in grid |
| `start_timestamp` | float | First frame timestamp (seconds) |
| `end_timestamp` | float | Last frame timestamp (seconds) |
| `duration` | float | Time span covered (seconds) |
| `width` | int | Grid image width (pixels) |
| `height` | int | Grid image height (pixels) |
| `image_buffer` | bytes | JPEG-encoded grid image |
| `base64_data` | str | Base64-encoded image for API |
| `frame_ids` | list | IDs of frames in grid |
| `cell_positions` | list | Position metadata for each cell |

## Temporal Prompts

The `get_grid_analysis_prompt()` method generates context for the PHI model:

```
This image is a 2x2 grid containing 4 keyframes from a video segment.
The frames are arranged in temporal order: left-to-right, top-to-bottom.

Grid Layout (read like a book - left to right, then next row):
- Top-left (1,1) = earliest frame in this segment
- Bottom-right (2,2) = latest frame in this segment

Frame Positions:
  - Position (1,1) - Frame at 0.00s
  - Position (1,2) - Frame at 2.50s
  - Position (2,1) - Frame at 5.00s
  - Position (2,2) - Frame at 7.50s

Time Span: 0.00s to 7.50s (duration: 7.50s)

When analyzing:
1. Consider the temporal progression from top-left to bottom-right
2. Note any changes, movements, or events across the sequence
3. Each cell represents a keyframe selected for significant visual content
```

## Best Practices

1. **Grid Size Selection**:
   - `n=2` (4 frames): Good for fast videos, fine-grained changes
   - `n=3` (9 frames): Balanced for most use cases
   - `n=4` (16 frames): Slower videos, broader context

2. **JPEG Quality**:
   - `90`: High quality, larger files
   - `80`: Good balance
   - `70`: Smaller files, some quality loss

3. **Empty Cells**:
   - Last grid may have fewer than n*n frames
   - Empty cells are filled with black
   - Model is informed of actual frame count
