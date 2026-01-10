"""
Adaptive Payload Optimizer - Dynamically adjusts images for API limits.

Ensures payloads fit within Azure PHI-4 limits by:
1. Calculating total payload size
2. Downscaling images if needed (m value)
3. Reducing grid count if needed (n value)
4. Adjusting JPEG quality

Target: Keep payload under 10MB for safety (Azure limit varies)
"""
from __future__ import annotations

import io
import math
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image


class PayloadOptimizer:
    """Optimizes image payloads to fit API size limits."""
    
    # Conservative limit - actual Azure limit may be higher
    MAX_PAYLOAD_SIZE = 10 * 1024 * 1024  # 10 MB
    TARGET_SIZE = 8 * 1024 * 1024  # 8 MB target for safety margin
    
    # Per-image limits
    MAX_IMAGE_SIZE = 2 * 1024 * 1024  # 2 MB per image
    TARGET_IMAGE_SIZE = 1 * 1024 * 1024  # 1 MB target per image
    
    # API constraints
    MAX_IMAGES_PER_REQUEST = 5  # PHI-4 multimodal limit
    
    def __init__(self, max_payload_size: Optional[int] = None):
        """
        Initialize optimizer.
        
        Args:
            max_payload_size: Optional custom payload limit in bytes.
        """
        self.max_payload_size = max_payload_size or self.MAX_PAYLOAD_SIZE
        self.target_size = int(self.max_payload_size * 0.8)  # 80% of max
    
    def calculate_payload_size(self, images: List[bytes]) -> int:
        """
        Calculate total payload size.
        
        Args:
            images: List of image buffers.
        
        Returns:
            Total size in bytes.
        """
        return sum(len(img) for img in images)
    
    def needs_optimization(self, images: List[bytes]) -> Tuple[bool, int]:
        """
        Check if payload needs optimization.
        
        Args:
            images: List of image buffers.
        
        Returns:
            Tuple of (needs_optimization, current_size).
        """
        current_size = self.calculate_payload_size(images)
        return current_size > self.target_size, current_size
    
    def calculate_scale_factor(
        self,
        current_size: int,
        target_size: Optional[int] = None,
    ) -> float:
        """
        Calculate scaling factor needed to reach target size.
        
        Args:
            current_size: Current payload size.
            target_size: Target size (uses instance target if None).
        
        Returns:
            Scale factor (e.g., 0.5 for 50% scaling).
        """
        target = target_size or self.target_size
        
        if current_size <= target:
            return 1.0
        
        # Image size scales roughly with area (width * height)
        # So we need to scale by sqrt of size ratio
        size_ratio = target / current_size
        scale_factor = math.sqrt(size_ratio)
        
        # Clamp to reasonable range
        return max(0.25, min(1.0, scale_factor))
    
    def downscale_image(
        self,
        image_buffer: bytes,
        scale_factor: float,
        quality: int = 85,
    ) -> bytes:
        """
        Downscale a single image.
        
        Args:
            image_buffer: Original image bytes.
            scale_factor: Scaling factor (0.0-1.0).
            quality: JPEG quality (1-100).
        
        Returns:
            Downscaled image bytes.
        """
        if scale_factor >= 1.0:
            return image_buffer
        
        try:
            # Decode image
            nparr = np.frombuffer(image_buffer, np.uint8)
            img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            
            if img is None:
                return image_buffer
            
            # Calculate new dimensions
            h, w = img.shape[:2]
            new_w = int(w * scale_factor)
            new_h = int(h * scale_factor)
            
            # Ensure minimum size
            new_w = max(320, new_w)
            new_h = max(240, new_h)
            
            # Resize
            resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
            
            # Encode with quality
            encode_params = [cv2.IMWRITE_JPEG_QUALITY, quality]
            success, encoded = cv2.imencode('.jpg', resized, encode_params)
            
            if success:
                return encoded.tobytes()
            
            return image_buffer
            
        except Exception as e:
            print(f"Warning: Failed to downscale image: {e}")
            return image_buffer
    
    def optimize_images(
        self,
        images: List[bytes],
        max_images: Optional[int] = None,
    ) -> Tuple[List[bytes], Dict[str, Any]]:
        """
        Optimize images to fit payload limit.
        
        Strategy:
        1. Check if optimization needed
        2. Try reducing quality first
        3. If still too large, downscale
        4. If still too large, reduce image count
        
        Args:
            images: List of image buffers.
            max_images: Optional limit on number of images.
        
        Returns:
            Tuple of (optimized_images, optimization_info).
        """
        if not images:
            return [], {"optimized": False, "reason": "no_images"}
        
        original_size = self.calculate_payload_size(images)
        original_count = len(images)
        
        # Check if optimization needed
        if original_size <= self.target_size:
            return images, {
                "optimized": False,
                "original_size": original_size,
                "original_count": original_count,
            }
        
        info = {
            "optimized": True,
            "original_size": original_size,
            "original_count": original_count,
            "steps": [],
        }
        
        # Step 1: Try reducing quality
        quality = 75
        optimized = [self.downscale_image(img, 1.0, quality) for img in images]
        new_size = self.calculate_payload_size(optimized)
        info["steps"].append({"action": "reduce_quality", "quality": quality, "size": new_size})
        
        if new_size <= self.target_size:
            info["final_size"] = new_size
            info["final_count"] = len(optimized)
            info["scale_factor"] = 1.0
            info["quality"] = quality
            return optimized, info
        
        # Step 2: Try downscaling
        scale_factor = self.calculate_scale_factor(new_size)
        optimized = [self.downscale_image(img, scale_factor, quality) for img in images]
        new_size = self.calculate_payload_size(optimized)
        info["steps"].append({"action": "downscale", "scale": scale_factor, "size": new_size})
        
        if new_size <= self.target_size:
            info["final_size"] = new_size
            info["final_count"] = len(optimized)
            info["scale_factor"] = scale_factor
            info["quality"] = quality
            return optimized, info
        
        # Step 3: Reduce image count if still too large
        if new_size > self.target_size:
            # Calculate how many images we can include
            avg_size = new_size / len(optimized)
            max_count = int(self.target_size / avg_size)
            max_count = max(1, min(max_count, len(optimized)))
            
            # Apply max_images limit if provided
            if max_images:
                max_count = min(max_count, max_images)
            
            # Sample uniformly
            if max_count < len(optimized):
                step = len(optimized) / max_count
                indices = [int(i * step) for i in range(max_count)]
                optimized = [optimized[i] for i in indices]
                new_size = self.calculate_payload_size(optimized)
                info["steps"].append({"action": "reduce_count", "count": max_count, "size": new_size})
        
        info["final_size"] = new_size
        info["final_count"] = len(optimized)
        info["scale_factor"] = scale_factor
        info["quality"] = quality
        
        return optimized, info
    
    def optimize_grid_stacks(
        self,
        grid_stacks: List[Any],
        max_grids: Optional[int] = None,
    ) -> Tuple[List[Any], Dict[str, Any]]:
        """
        Optimize grid stack images.
        
        Args:
            grid_stacks: List of GridStack objects.
            max_grids: Optional limit on number of grids.
        
        Returns:
            Tuple of (optimized_grids, optimization_info).
        """
        if not grid_stacks:
            return [], {"optimized": False}
        
        # CRITICAL: Enforce API limit of 5 images per request
        if max_grids is None:
            max_grids = self.MAX_IMAGES_PER_REQUEST
        else:
            max_grids = min(max_grids, self.MAX_IMAGES_PER_REQUEST)
        
        # Extract image buffers
        images = [grid.image_buffer for grid in grid_stacks]
        
        # Optimize
        optimized_images, info = self.optimize_images(images, max_images=max_grids)
        
        # If count was reduced, select grids uniformly
        if len(optimized_images) < len(grid_stacks):
            count = len(optimized_images)
            step = len(grid_stacks) / count
            indices = [int(i * step) for i in range(count)]
            selected_grids = [grid_stacks[i] for i in indices]
        else:
            selected_grids = grid_stacks
        
        # Update grid buffers with optimized images
        for i, grid in enumerate(selected_grids):
            if i < len(optimized_images):
                grid.image_buffer = optimized_images[i]
                # Update base64
                import base64
                grid.base64_data = base64.b64encode(optimized_images[i]).decode("utf-8")
        
        return selected_grids, info


def get_optimizer() -> PayloadOptimizer:
    """Get a payload optimizer instance."""
    return PayloadOptimizer()
