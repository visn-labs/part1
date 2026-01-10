"""
PHI-4 Reasoning Advisor - Determines optimal parameters for video analysis.

Uses PHI-4 reasoning model to analyze query complexity and determine:
- n: Optimal grid size (2x2, 3x3, 4x4)
- max_grids: Maximum number of grids to send
- downscale_factor: Image resolution scaling factor
"""
from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import httpx

from ..config import get_settings


class ReasoningAdvisor:
    """Analyzes queries using PHI-4 reasoning to determine optimal parameters."""
    
    def __init__(self):
        """Initialize the reasoning advisor."""
        settings = get_settings()
        self.endpoint = settings.phi4_endpoint
        self.api_key = settings.phi4_api_key
        
        # PHI-4 reasoning model name
        self.reasoning_model = "Phi-4-reasoning"
        
        # API constraints
        self.max_images_per_request = 5
        self.max_payload_mb = 10
        
    async def determine_parameters(
        self,
        query: str,
        available_keyframes: int,
        intent_mode: str = "summary",
        intricacy: str = "medium",
    ) -> Dict[str, Any]:
        """
        Use PHI-4 reasoning to determine optimal analysis parameters.
        
        Args:
            query: User's query or task description.
            available_keyframes: Total number of keyframes available.
            intent_mode: Analysis mode (summary, reasoning, metadata).
            intricacy: Query intricacy level (low, medium, high).
        
        Returns:
            Dict with keys: grid_size, max_grids, downscale_factor, reasoning.
        """
        # Build reasoning prompt
        prompt = self._build_reasoning_prompt(
            query, available_keyframes, intent_mode, intricacy
        )
        
        try:
            # Call PHI-4 reasoning model
            async with httpx.AsyncClient(timeout=30.0) as client:
                headers = {"Content-Type": "application/json"}
                if self.api_key:
                    headers["Authorization"] = f"Bearer {self.api_key}"
                
                payload = {
                    "model": self.reasoning_model,
                    "messages": [
                        {"role": "system", "content": self._get_system_prompt()},
                        {"role": "user", "content": prompt},
                    ],
                    "temperature": 0.3,
                    "max_tokens": 500,
                }
                
                response = await client.post(
                    self.endpoint,
                    json=payload,
                    headers=headers,
                )
                
                if response.status_code == 200:
                    data = response.json()
                    reasoning_output = self._parse_response(data)
                    return self._extract_parameters(reasoning_output, available_keyframes)
                else:
                    # Fallback to rule-based
                    print(f"Reasoning API failed ({response.status_code}), using fallback")
                    return self._fallback_parameters(
                        available_keyframes, intent_mode, intricacy
                    )
        
        except Exception as e:
            print(f"Reasoning advisor error: {e}, using fallback")
            return self._fallback_parameters(
                available_keyframes, intent_mode, intricacy
            )
    
    def _get_system_prompt(self) -> str:
        """Get system prompt for reasoning model."""
        return """You are a video analysis parameter optimizer. Your job is to determine the optimal parameters for analyzing video keyframes given API constraints.

CRITICAL CONSTRAINTS:
- Maximum 5 images per API request (HARD LIMIT)
- Each "grid image" contains N×N keyframes arranged in a grid
- If grid_size=3, then one grid contains 3×3=9 individual keyframes in one image
- If we send 2 grids, we send 2 images total (not 18 images)
- Target payload size: 8-10 MB

Your task: Given a query and keyframe count, determine:
1. grid_size (n): How many keyframes per grid (2×2=4, 3×3=9, 4×4=16)
2. max_grids: Maximum number of grid images to send (MUST be ≤5)
3. downscale_factor: Image scaling factor (1.0=full res, 0.5=half res, 0.25=quarter res)

REASONING GUIDELINES:
- Simple queries (count, detect objects): Small grids (2×2), fewer grids (1-2), high downscale (0.5)
- Medium queries (summarize, describe): Medium grids (3×3), moderate grids (2-3), medium downscale (0.75)
- Complex queries (relationships, reasoning): Larger grids (4×4), more grids (3-5), minimal downscale (1.0)
- More keyframes available → Can send more grids if query is complex
- Fewer keyframes → Must use all efficiently

OUTPUT FORMAT:
Provide your reasoning, then output EXACTLY in this format:
GRID_SIZE: <2|3|4>
MAX_GRIDS: <1-5>
DOWNSCALE: <0.25|0.5|0.75|1.0>"""
    
    def _build_reasoning_prompt(
        self,
        query: str,
        available_keyframes: int,
        intent_mode: str,
        intricacy: str,
    ) -> str:
        """Build prompt for reasoning model."""
        return f"""Analyze this video query and determine optimal parameters:

QUERY: "{query}"

CONTEXT:
- Available keyframes: {available_keyframes}
- Intent mode: {intent_mode}
- Intricacy level: {intricacy}
- API constraint: Maximum 5 images per request

TASK:
1. Assess query complexity
2. Consider available keyframes
3. Determine optimal grid_size, max_grids, and downscale_factor
4. Ensure max_grids ≤ 5 (CRITICAL)
5. Balance detail vs payload size

Provide your reasoning and parameters."""
    
    def _parse_response(self, data: Dict[str, Any]) -> str:
        """Parse API response to get reasoning output."""
        choices = data.get("choices", [])
        if choices:
            message = choices[0].get("message", {})
            content = message.get("content", "")
            return content
        return ""
    
    def _extract_parameters(
        self, reasoning_output: str, available_keyframes: int
    ) -> Dict[str, Any]:
        """Extract parameters from reasoning model output."""
        # Default values
        grid_size = 3
        max_grids = 2
        downscale = 0.75
        
        try:
            lines = reasoning_output.split("\n")
            for line in lines:
                line = line.strip()
                if line.startswith("GRID_SIZE:"):
                    grid_size = int(line.split(":")[1].strip())
                elif line.startswith("MAX_GRIDS:"):
                    max_grids = int(line.split(":")[1].strip())
                elif line.startswith("DOWNSCALE:"):
                    downscale = float(line.split(":")[1].strip())
        except Exception as e:
            print(f"Failed to parse reasoning output: {e}")
        
        # Enforce constraints
        grid_size = max(2, min(4, grid_size))
        max_grids = max(1, min(5, max_grids))
        downscale = max(0.25, min(1.0, downscale))
        
        # Calculate total frames
        frames_per_grid = grid_size * grid_size
        total_frames_target = frames_per_grid * max_grids
        total_frames_target = min(total_frames_target, available_keyframes)
        
        return {
            "grid_size": grid_size,
            "max_grids": max_grids,
            "downscale_factor": downscale,
            "total_frames_target": total_frames_target,
            "reasoning": reasoning_output,
            "source": "phi4_reasoning",
        }
    
    def _fallback_parameters(
        self,
        available_keyframes: int,
        intent_mode: str,
        intricacy: str,
    ) -> Dict[str, Any]:
        """
        Rule-based fallback when reasoning model unavailable.
        
        CRITICAL: Ensures max_grids never exceeds 5 (API limit).
        """
        # Map intricacy to parameters
        if intricacy == "low":
            grid_size = 2  # 2×2 = 4 frames per grid
            max_grids = 2
            downscale = 0.5
        elif intricacy == "high":
            grid_size = 3  # 3×3 = 9 frames per grid
            max_grids = 3
            downscale = 0.9
        else:  # medium
            grid_size = 3  # 3×3 = 9 frames per grid
            max_grids = 2
            downscale = 0.75
        
        # CRITICAL: Enforce API limit
        max_grids = min(max_grids, 5)
        
        # Adjust based on available keyframes
        frames_per_grid = grid_size * grid_size
        max_possible_grids = available_keyframes // frames_per_grid
        max_grids = min(max_grids, max_possible_grids, 5)
        
        # Ensure at least 1 grid
        if max_grids < 1:
            max_grids = 1
            # Reduce grid size if not enough keyframes
            if available_keyframes < frames_per_grid:
                if available_keyframes >= 4:
                    grid_size = 2
                else:
                    grid_size = 2  # Will use what's available
        
        total_frames_target = min(
            frames_per_grid * max_grids,
            available_keyframes
        )
        
        return {
            "grid_size": grid_size,
            "max_grids": max_grids,
            "downscale_factor": downscale,
            "total_frames_target": total_frames_target,
            "reasoning": f"Fallback (intricacy={intricacy}, mode={intent_mode})",
            "source": "rule_based_fallback",
        }


def get_reasoning_advisor() -> ReasoningAdvisor:
    """Get a reasoning advisor instance."""
    return ReasoningAdvisor()
