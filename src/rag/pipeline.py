"""
RAG Pipeline for grid-aware video analysis.

This module implements the main RAG pipeline that uses PHI-4 multimodal model
to analyze grid-stacked keyframes for video summarization, reasoning, and
metadata generation.
"""
from __future__ import annotations

import base64
from typing import Any, Dict, List, Optional

import httpx

from ..config import get_settings
from ..storage.client import BaseKeyframeStorage, AzureBlobClient
from ..grid_stacker import KeyframeGridStacker, GridStack
from ..prompts import templates
from ..utils.payload_optimizer import get_optimizer
from .reasoning_advisor import get_reasoning_advisor


class RagPipeline:
    """
    Base RAG pipeline for video analysis.
    
    Handles fetching keyframes, building prompts, and calling the PHI model.
    """
    
    def __init__(
        self,
        storage: Optional[BaseKeyframeStorage] = None,
        metadata_store: Optional[Dict[str, Any]] = None,
    ):
        """
        Initialize the RAG pipeline.
        
        Args:
            storage: Keyframe storage backend.
            metadata_store: Optional metadata cache.
        """
        settings = get_settings()
        self.storage = storage or AzureBlobClient()
        self.metadata_store = metadata_store or {}
        
        self.model_endpoint = settings.phi4_endpoint or "http://localhost:8001/v1/chat/completions"
        self.model_api_key = settings.phi4_api_key
        self.model_name = settings.phi4_model_name
        
        self._default_headers: Dict[str, str] = {"Content-Type": "application/json"}
        if self.model_api_key:
            self._default_headers.update({
                "Authorization": f"Bearer {self.model_api_key}",
                "api-key": self.model_api_key,
            })
    
    def _convert_messages_for_azure(
        self,
        messages: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """
        Convert messages to Azure OpenAI compatible format.
        
        Azure OpenAI expects image_url format with proper data URL structure.
        """
        converted = []
        for msg in messages:
            if msg["role"] == "system":
                converted.append({"role": "system", "content": str(msg["content"])})
            elif msg["role"] == "user":
                content = msg["content"]
                if isinstance(content, str):
                    converted.append({"role": "user", "content": content})
                elif isinstance(content, list):
                    # Convert list content to Azure format
                    azure_content = []
                    for item in content:
                        if isinstance(item, dict):
                            if item.get("type") == "text":
                                azure_content.append({
                                    "type": "text",
                                    "text": str(item.get("text", ""))
                                })
                            elif item.get("type") == "image_url":
                                # Azure expects data:image/jpeg;base64,... format
                                image_url = item.get("image_url", {})
                                url = image_url.get("url", "") if isinstance(image_url, dict) else str(image_url)
                                azure_content.append({
                                    "type": "image_url",
                                    "image_url": {"url": url}
                                })
                    converted.append({"role": "user", "content": azure_content})
            else:
                converted.append(msg)
        return converted

    async def _call_model(
        self,
        messages: List[Dict[str, Any]],
        max_tokens: int = 1500,
    ) -> str:
        """
        Call the PHI model endpoint.
        
        Args:
            messages: OpenAI-format messages list.
            max_tokens: Maximum response tokens.
            
        Returns:
            Model response text.
        """
        # Check if endpoint is configured
        if not self.model_endpoint:
            return "Error: Model endpoint not configured. Set AZURE_PHI_ENDPOINT environment variable."
        
        async with httpx.AsyncClient(timeout=120) as client:
            try:
                # Convert messages for Azure OpenAI compatibility
                azure_messages = self._convert_messages_for_azure(messages)
                
                # Count images being sent for debugging
                image_count = 0
                for msg in azure_messages:
                    if isinstance(msg.get("content"), list):
                        for item in msg["content"]:
                            if isinstance(item, dict) and item.get("type") == "image_url":
                                image_count += 1
                
                # Log payload info
                print(f"Sending {image_count} images to PHI-4 API (limit: 5)")
                
                # CRITICAL: Enforce API limit
                if image_count > 5:
                    print(f"ERROR: Attempting to send {image_count} images, exceeds API limit of 5")
                    return f"Error: Payload contains {image_count} images, but API maximum is 5. Please reduce grid count or grid size."
                
                payload = {
                    "messages": azure_messages,
                    "max_tokens": max_tokens,
                    "temperature": 0.7,
                    "model": self.model_name,  # Always include model name for Azure AI Foundry
                }
                
                resp = await client.post(
                    self.model_endpoint,
                    json=payload,
                    headers=dict(self._default_headers),
                )
                
                # Handle error responses with more detail
                if resp.status_code >= 400:
                    error_detail = resp.text
                    try:
                        error_json = resp.json()
                        error_detail = error_json.get("error", {}).get("message", resp.text)
                    except Exception:
                        pass
                    return f"Error from model API ({resp.status_code}): {error_detail}"
                
                data = resp.json()
                
                # Parse response
                choices = data.get("choices") or []
                if choices:
                    message = choices[0].get("message", {})
                    content = message.get("content")
                    if isinstance(content, str):
                        return content
                    if isinstance(content, list):
                        parts = []
                        for item in content:
                            if isinstance(item, dict) and item.get("text"):
                                parts.append(str(item["text"]))
                        if parts:
                            return "\n".join(parts)
                
                return str(data)
                
            except httpx.TimeoutException:
                return "Error: Model request timed out. Try reducing the number of frames or grid size."
            except httpx.ConnectError:
                return "Error: Could not connect to model endpoint. Check network and endpoint configuration."
            except Exception as e:
                return f"Error calling model: {str(e)}"


class GridAwareRagPipeline(RagPipeline):
    """
    Grid-aware RAG pipeline for video analysis.
    
    This pipeline uses grid-stacked keyframes (NxN images) for efficient
    multi-frame analysis. The PHI model receives context about the temporal
    arrangement of frames within each grid.
    """
    
    def __init__(
        self,
        storage: Optional[BaseKeyframeStorage] = None,
        metadata_store: Optional[Dict[str, Any]] = None,
        default_grid_size: int = 2,
    ):
        """
        Initialize the grid-aware RAG pipeline.
        
        Args:
            storage: Keyframe storage backend.
            metadata_store: Optional metadata cache.
            default_grid_size: Default NxN grid dimension.
        """
        super().__init__(storage, metadata_store)
        settings = get_settings()
        self.default_grid_size = default_grid_size or settings.default_grid_size
        self.stacker = KeyframeGridStacker(n=self.default_grid_size)
    
    def create_grid_stacks(
        self,
        keyframes: List[Dict[str, Any]],
        n: Optional[int] = None,
    ) -> List[GridStack]:
        """
        Create grid stacks from keyframes.
        
        Args:
            keyframes: List of keyframe dicts with buffer and timestamp.
            n: Optional grid dimension override.
            
        Returns:
            List of GridStack objects.
        """
        if n and n != self.stacker.n:
            stacker = KeyframeGridStacker(n=n)
        else:
            stacker = self.stacker
        
        return stacker.create_all_grids(keyframes)
    
    def _build_grid_messages(
        self,
        grids: List[GridStack],
        query: str,
        mode: str = "summary",
        video_metadata: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """
        Build messages for grid-based analysis.
        
        Args:
            grids: List of GridStack objects.
            query: User query or task description.
            mode: Analysis mode (summary, reasoning, metadata).
            video_metadata: Optional video-level metadata.
            
        Returns:
            OpenAI-format messages list.
        """
        if not grids:
            raise ValueError("No grids provided for analysis")
        
        # Calculate totals for context
        total_frames = sum(g.frame_count for g in grids)
        time_start = grids[0].start_timestamp if grids else 0
        time_end = grids[-1].end_timestamp if grids else 0
        grid_size = grids[0].n if grids else 2
        
        # Select appropriate system prompt and task description
        if mode == "reasoning":
            system_prompt = templates.SYSTEM_REASONING_GRID
            task_prefix = f"""## VIDEO ANALYSIS TASK

You will analyze a video through {len(grids)} grid image(s), each containing keyframes from the SAME continuous video.

**CRITICAL**: The following image(s) show {total_frames} keyframes from ONE video ({time_start:.2f}s to {time_end:.2f}s).
Each grid is a {grid_size}×{grid_size} arrangement. Read frames left-to-right, top-to-bottom (row-major order).

Answer the question by analyzing ALL frames as a temporal sequence from a single video."""
        elif mode == "metadata":
            system_prompt = templates.SYSTEM_METADATA_GRID
            task_prefix = f"""## METADATA EXTRACTION TASK

Extract structured metadata from {total_frames} keyframes of ONE video, presented as {len(grids)} grid image(s).
Time span: {time_start:.2f}s to {time_end:.2f}s

**CRITICAL**: Count UNIQUE entities only. Same person/object appearing in multiple frames = 1 entity."""
        else:  # summary
            system_prompt = templates.SYSTEM_SUMMARY_GRID
            task_prefix = f"""## VIDEO SUMMARIZATION TASK

Summarize the video content shown in {total_frames} keyframes from ONE continuous video.
The keyframes span from {time_start:.2f}s to {time_end:.2f}s and are presented as {len(grids)} {grid_size}×{grid_size} grid(s).

**CRITICAL**: All frames show the SAME scene at different times. Analyze as one video, not separate images."""
        
        # Build user content with grid images and context
        user_content: List[Dict[str, Any]] = [
            {"type": "text", "text": task_prefix},
        ]
        
        if query:
            user_content.append({
                "type": "text",
                "text": f"\n**USER QUESTION**: {query}\n",
            })
        
        # Add video metadata if available
        if video_metadata:
            meta_text = f"\n**VIDEO METADATA**:\n"
            for key, value in video_metadata.items():
                meta_text += f"- {key}: {value}\n"
            user_content.append({"type": "text", "text": meta_text})
        
        # Add each grid with temporal context
        total_grids = len(grids)
        for idx, grid in enumerate(grids):
            # Add grid context prompt
            grid_prompt = self.stacker.get_grid_analysis_prompt(grid)
            user_content.append({
                "type": "text",
                "text": f"\n{'='*50}\nGRID IMAGE {idx + 1} of {total_grids}\n{'='*50}\n{grid_prompt}\n",
            })
            
            # Add grid image
            user_content.append({
                "type": "image_url",
                "image_url": {
                    "url": grid.data_url,
                },
            })
        
        # Add final reminder about interpretation
        reminder = """
**FINAL REMINDER**: 
- The grid image above contains keyframes from ONE video
- Read frames in order: Row 1 (left→right), Row 2 (left→right), etc.
- Same person/object in multiple frames = 1 entity (they moved or time passed)
- Provide your analysis based on this understanding."""
        
        user_content.append({"type": "text", "text": reminder})
        
        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ]
    
    async def summarize_video(
        self,
        keyframes: List[Dict[str, Any]],
        video_id: str,
        query: Optional[str] = None,
        grid_size: Optional[int] = None,
        video_metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Generate a summary of the video content.
        
        Args:
            keyframes: List of keyframe dicts.
            video_id: Video identifier.
            query: Optional specific summarization query.
            grid_size: Optional grid dimension override.
            video_metadata: Optional video-level metadata.
            
        Returns:
            Summary response dict.
        """
        grids = self.create_grid_stacks(keyframes, n=grid_size)
        
        if not grids:
            return {
                "video_id": video_id,
                "error": "No grids could be created from keyframes",
                "summary": None,
            }
        
        # OPTIMIZE PAYLOAD BEFORE SENDING
        optimizer = get_optimizer()
        original_count = len(grids)
        grids, opt_info = optimizer.optimize_grid_stacks(grids)
        
        if opt_info.get("optimized"):
            print(f"Payload optimized: {original_count} -> {len(grids)} grids, "
                  f"{opt_info['original_size']//1024}KB -> {opt_info['final_size']//1024}KB")
        
        # Use global video summary prompt if no specific query provided
        default_query = """Provide a comprehensive GLOBAL summary of this video.

Describe:
1. The overall scene/setting and what is happening
2. Key events or activities that occur from beginning to end
3. Any notable changes or patterns throughout the video
4. The general narrative or story the video tells

Treat all frames as moments from one continuous video, not separate images. Focus on the video as a whole."""
        
        messages = self._build_grid_messages(
            grids,
            query=query or default_query,
            mode="summary",
            video_metadata=video_metadata,
        )
        
        response = await self._call_model(messages)
        
        return {
            "video_id": video_id,
            "mode": "summary",
            "grid_count": len(grids),
            "grid_size": grids[0].n if grids else self.default_grid_size,
            "total_frames": sum(g.frame_count for g in grids),
            "time_range": {
                "start": grids[0].start_timestamp if grids else 0,
                "end": grids[-1].end_timestamp if grids else 0,
            },
            "summary": response,
            "grids": [g.to_dict() for g in grids],
        }
    
    async def reason_video(
        self,
        keyframes: List[Dict[str, Any]],
        video_id: str,
        question: str,
        grid_size: Optional[int] = None,
        video_metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Answer a question about the video content.
        
        Args:
            keyframes: List of keyframe dicts.
            video_id: Video identifier.
            question: Question to answer.
            grid_size: Optional grid dimension override.
            video_metadata: Optional video-level metadata.
            
        Returns:
            Reasoning response dict.
        """
        if not question:
            raise ValueError("Question is required for reasoning")
        
        grids = self.create_grid_stacks(keyframes, n=grid_size)
        
        if not grids:
            return {
                "video_id": video_id,
                "error": "No grids could be created from keyframes",
                "answer": None,
            }
        
        # OPTIMIZE PAYLOAD BEFORE SENDING
        optimizer = get_optimizer()
        original_count = len(grids)
        grids, opt_info = optimizer.optimize_grid_stacks(grids)
        
        if opt_info.get("optimized"):
            print(f"Payload optimized: {original_count} -> {len(grids)} grids, "
                  f"{opt_info['original_size']//1024}KB -> {opt_info['final_size']//1024}KB")
        
        messages = self._build_grid_messages(
            grids,
            query=question,
            mode="reasoning",
            video_metadata=video_metadata,
        )
        
        response = await self._call_model(messages)
        
        return {
            "video_id": video_id,
            "mode": "reasoning",
            "question": question,
            "grid_count": len(grids),
            "grid_size": grids[0].n if grids else self.default_grid_size,
            "total_frames": sum(g.frame_count for g in grids),
            "time_range": {
                "start": grids[0].start_timestamp if grids else 0,
                "end": grids[-1].end_timestamp if grids else 0,
            },
            "answer": response,
            "evidence_grids": [g.to_dict() for g in grids],
        }
    
    async def generate_cluster_metadata(
        self,
        keyframes: List[Dict[str, Any]],
        video_id: str,
        cluster_id: str,
        grid_size: Optional[int] = None,
        video_metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Generate structured metadata for a cluster of keyframes.
        
        Args:
            keyframes: List of keyframe dicts.
            video_id: Video identifier.
            cluster_id: Cluster identifier.
            grid_size: Optional grid dimension override.
            video_metadata: Optional video-level metadata.
            
        Returns:
            Metadata response dict.
        """
        grids = self.create_grid_stacks(keyframes, n=grid_size)
        
        if not grids:
            return {
                "video_id": video_id,
                "cluster_id": cluster_id,
                "error": "No grids could be created from keyframes",
                "metadata": None,
            }
        
        # Build enhanced metadata with cluster context
        enhanced_metadata = video_metadata.copy() if video_metadata else {}
        enhanced_metadata["cluster_id"] = cluster_id
        
        # OPTIMIZE PAYLOAD BEFORE SENDING
        optimizer = get_optimizer()
        original_count = len(grids)
        grids, opt_info = optimizer.optimize_grid_stacks(grids)
        
        if opt_info.get("optimized"):
            print(f"Payload optimized: {original_count} -> {len(grids)} grids, "
                  f"{opt_info['original_size']//1024}KB -> {opt_info['final_size']//1024}KB")
        
        messages = self._build_grid_messages(
            grids,
            query=f"Generate comprehensive metadata for cluster '{cluster_id}' including: objects detected, activities, environment, temporal patterns, and any anomalies.",
            mode="metadata",
            video_metadata=enhanced_metadata,
        )
        
        response = await self._call_model(messages, max_tokens=2000)
        
        return {
            "video_id": video_id,
            "cluster_id": cluster_id,
            "mode": "metadata",
            "grid_count": len(grids),
            "grid_size": grids[0].n if grids else self.default_grid_size,
            "total_frames": sum(g.frame_count for g in grids),
            "time_range": {
                "start": grids[0].start_timestamp if grids else 0,
                "end": grids[-1].end_timestamp if grids else 0,
            },
            "metadata": response,
            "source_grids": [g.to_dict() for g in grids],
        }


__all__ = ["RagPipeline", "GridAwareRagPipeline"]
