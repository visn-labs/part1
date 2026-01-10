"""
Visual Reasoning Agent - Grid-based visual analysis with recursive state.

The Visual Reasoning Agent:
1. Receives grids with burned-in metadata
2. Maintains "State Summary" across batch iterations
3. Uses PHI model for analysis
4. Tracks visual evidence chain
5. Handles iterative refinement
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

from ..config import get_settings
from ..state.session import SessionState
from ..state.memory import VisualMemoryEntry, MemoryPriority


class ReasoningMode(str, Enum):
    """Mode of visual reasoning."""
    SINGLE_PASS = "single_pass"  # One grid, one response
    RECURSIVE = "recursive"      # Multiple grids, accumulating state
    TRACKING = "tracking"        # Object tracking across grids


@dataclass
class VisualEvidence:
    """
    Evidence extracted from visual analysis.
    """
    
    frame_id: str
    """Identifier of the source frame."""
    
    timestamp: str
    """Timestamp of the observation."""
    
    camera_id: str
    """Camera that captured this."""
    
    description: str
    """Description of what was observed."""
    
    confidence: float = 0.8
    """Confidence in observation (0-1)."""
    
    bounding_box: Optional[Dict[str, int]] = None
    """Optional bounding box {x, y, w, h}."""
    
    entity_type: Optional[str] = None
    """Type of entity (person, vehicle, etc.)."""
    
    entity_attributes: Dict[str, Any] = field(default_factory=dict)
    """Entity attributes (color, clothing, etc.)."""
    
    related_evidence: List[str] = field(default_factory=list)
    """IDs of related evidence entries."""
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "frame_id": self.frame_id,
            "timestamp": self.timestamp,
            "camera_id": self.camera_id,
            "description": self.description,
            "confidence": self.confidence,
            "bounding_box": self.bounding_box,
            "entity_type": self.entity_type,
            "entity_attributes": self.entity_attributes,
            "related_evidence": self.related_evidence,
        }


@dataclass
class ReasoningChain:
    """
    A chain of reasoning steps with accumulated state.
    """
    
    chain_id: str
    """Unique identifier for this chain."""
    
    query: str
    """Original user query."""
    
    mode: ReasoningMode
    """Reasoning mode being used."""
    
    steps: List[Dict[str, Any]] = field(default_factory=list)
    """Individual reasoning steps."""
    
    state_summary: str = ""
    """Accumulated state summary across steps."""
    
    evidence: List[VisualEvidence] = field(default_factory=list)
    """Visual evidence collected."""
    
    conclusions: List[str] = field(default_factory=list)
    """Conclusions drawn."""
    
    confidence: float = 0.0
    """Overall confidence in chain."""
    
    is_complete: bool = False
    """Whether reasoning is complete."""
    
    needs_more_data: bool = False
    """Whether more frames are needed."""
    
    def add_step(
        self,
        step_number: int,
        grid_id: str,
        analysis: str,
        new_evidence: List[VisualEvidence],
        updated_state: str,
    ):
        """Add a reasoning step to the chain."""
        self.steps.append({
            "step_number": step_number,
            "grid_id": grid_id,
            "timestamp": datetime.now().isoformat(),
            "analysis": analysis,
            "evidence_count": len(new_evidence),
        })
        self.evidence.extend(new_evidence)
        self.state_summary = updated_state
    
    def get_state_for_next_step(self) -> Dict[str, Any]:
        """Get state context for next reasoning step."""
        return {
            "step_number": len(self.steps) + 1,
            "previous_state": self.state_summary,
            "evidence_summary": [e.description for e in self.evidence[-5:]],
            "query": self.query,
        }
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "chain_id": self.chain_id,
            "query": self.query,
            "mode": self.mode.value,
            "steps": self.steps,
            "state_summary": self.state_summary,
            "evidence": [e.to_dict() for e in self.evidence],
            "conclusions": self.conclusions,
            "confidence": self.confidence,
            "is_complete": self.is_complete,
            "needs_more_data": self.needs_more_data,
        }


class VisualReasoningAgent:
    """
    Agent for visual analysis and reasoning over grid images.
    
    Key features:
    - Recursive state management for multi-grid analysis
    - Evidence chain tracking
    - Integration with burned-in metadata
    - Visual memory updates
    """
    
    # Prompt templates for PHI model
    SINGLE_PASS_SYSTEM = """You are an expert video surveillance analyst. 
You will analyze a grid of keyframes from surveillance footage.
Each cell in the grid contains a frame with burned-in metadata (timestamp, camera name, frame ID).
Use this metadata to provide precise temporal and spatial references in your analysis.
Be concise but thorough. Focus on answering the user's specific question."""

    RECURSIVE_SYSTEM = """You are an expert video surveillance analyst processing sequential batches.
You will analyze a grid of keyframes with burned-in metadata.

PREVIOUS STATE SUMMARY:
{previous_state}

Build upon this previous analysis. Reference earlier observations when relevant.
Update your understanding based on new frames. Track continuity of events/objects.
Provide an UPDATED STATE SUMMARY at the end of your response that captures:
- Key entities observed
- Timeline of events
- Any patterns or anomalies
- Open questions remaining"""

    TRACKING_SYSTEM = """You are an expert video surveillance analyst tracking a specific target.
TARGET DESCRIPTION: {target_description}

You will analyze a grid of keyframes with burned-in metadata.
Your primary task is to identify and track the target across frames.

PREVIOUS TRACKING STATE:
{previous_state}

For each grid:
1. Identify if target is present in any frame
2. Note frame ID and timestamp when target appears
3. Describe target location/movement direction
4. Note any interactions or significant events

Provide UPDATED TRACKING STATE including:
- Last known location (frame ID, camera, timestamp)
- Movement direction
- Confidence level
- Next likely location prediction"""

    def __init__(self):
        """Initialize the Visual Reasoning Agent."""
        self.settings = get_settings()
        self.active_chains: Dict[str, ReasoningChain] = {}
    
    def create_reasoning_chain(
        self,
        query: str,
        mode: ReasoningMode = ReasoningMode.SINGLE_PASS,
        target_description: Optional[str] = None,
    ) -> ReasoningChain:
        """
        Create a new reasoning chain.
        
        Args:
            query: User's query.
            mode: Reasoning mode.
            target_description: For tracking mode, the target description.
            
        Returns:
            New ReasoningChain.
        """
        chain_id = f"chain_{int(time.time()*1000)}"
        
        chain = ReasoningChain(
            chain_id=chain_id,
            query=query,
            mode=mode,
        )
        
        if target_description:
            chain.state_summary = f"Tracking target: {target_description}\nStatus: Search initiated"
        
        self.active_chains[chain_id] = chain
        return chain
    
    def build_analysis_prompt(
        self,
        chain: ReasoningChain,
        grid_metadata: Dict[str, Any],
        additional_context: Optional[Dict[str, Any]] = None,
    ) -> Tuple[str, str]:
        """
        Build prompts for PHI model analysis.
        
        Args:
            chain: Active reasoning chain.
            grid_metadata: Metadata about the grid being analyzed.
            additional_context: Optional additional context.
            
        Returns:
            Tuple of (system_prompt, user_prompt).
        """
        # Build system prompt based on mode
        if chain.mode == ReasoningMode.SINGLE_PASS:
            system_prompt = self.SINGLE_PASS_SYSTEM
        
        elif chain.mode == ReasoningMode.RECURSIVE:
            previous_state = chain.state_summary or "No previous analysis."
            system_prompt = self.RECURSIVE_SYSTEM.format(
                previous_state=previous_state
            )
        
        elif chain.mode == ReasoningMode.TRACKING:
            # Extract target from query or state
            target = ""
            if "target:" in chain.state_summary.lower():
                target = chain.state_summary.split("target:")[-1].split("\n")[0].strip()
            
            previous_state = chain.state_summary or "Tracking not yet started."
            system_prompt = self.TRACKING_SYSTEM.format(
                target_description=target,
                previous_state=previous_state,
            )
        
        else:
            system_prompt = self.SINGLE_PASS_SYSTEM
        
        # Build user prompt
        user_parts = []
        
        # Add context if available
        if additional_context:
            if "cluster_pulse" in additional_context:
                user_parts.append(f"LOCATION CONTEXT: {additional_context['cluster_pulse']}")
            if "time_context" in additional_context:
                user_parts.append(f"TIME: {additional_context['time_context']}")
        
        # Add grid metadata
        user_parts.append(f"GRID INFO: {grid_metadata.get('grid_size', 'N/A')} grid, "
                         f"Frames: {grid_metadata.get('start_frame', '?')} - {grid_metadata.get('end_frame', '?')}")
        
        # Add main query
        user_parts.append(f"\nQUESTION: {chain.query}")
        
        # For recursive/tracking, add instruction for state update
        if chain.mode in [ReasoningMode.RECURSIVE, ReasoningMode.TRACKING]:
            user_parts.append("\n[Remember to provide UPDATED STATE SUMMARY at the end]")
        
        user_prompt = "\n".join(user_parts)
        
        return system_prompt, user_prompt
    
    def parse_analysis_response(
        self,
        response: str,
        chain: ReasoningChain,
        grid_metadata: Dict[str, Any],
    ) -> Tuple[str, List[VisualEvidence], str]:
        """
        Parse PHI model response into structured data.
        
        Args:
            response: Model response text.
            chain: Active reasoning chain.
            grid_metadata: Grid metadata.
            
        Returns:
            Tuple of (analysis, evidence_list, updated_state).
        """
        # Extract state summary if present
        updated_state = chain.state_summary
        analysis = response
        
        state_markers = ["UPDATED STATE SUMMARY:", "STATE SUMMARY:", "TRACKING STATE:"]
        for marker in state_markers:
            if marker in response:
                parts = response.split(marker)
                analysis = parts[0].strip()
                updated_state = parts[1].strip() if len(parts) > 1 else chain.state_summary
                break
        
        # Extract evidence from analysis
        evidence = self._extract_evidence(analysis, grid_metadata)
        
        return analysis, evidence, updated_state
    
    def _extract_evidence(
        self,
        analysis: str,
        grid_metadata: Dict[str, Any],
    ) -> List[VisualEvidence]:
        """Extract visual evidence from analysis text."""
        evidence = []
        
        # Look for frame references
        import re
        frame_pattern = r'frame\s*(\d+)|F(\d+)|frame_id[:\s]*(\d+)'
        matches = re.findall(frame_pattern, analysis, re.IGNORECASE)
        
        for match in matches:
            frame_num = next((m for m in match if m), None)
            if frame_num:
                # Find context around this reference
                idx = analysis.lower().find(f"frame {frame_num}") 
                if idx == -1:
                    idx = analysis.lower().find(f"f{frame_num}")
                
                # Extract surrounding sentence
                start = max(0, analysis.rfind('.', 0, idx) + 1)
                end = analysis.find('.', idx)
                if end == -1:
                    end = len(analysis)
                
                description = analysis[start:end].strip()
                
                evidence.append(VisualEvidence(
                    frame_id=frame_num,
                    timestamp=grid_metadata.get("timestamps", {}).get(frame_num, ""),
                    camera_id=grid_metadata.get("camera_id", ""),
                    description=description,
                ))
        
        # Look for entity mentions
        entity_patterns = [
            (r'(person|individual|man|woman|child)', 'person'),
            (r'(car|vehicle|truck|van|suv|sedan)', 'vehicle'),
            (r'(dog|cat|animal)', 'animal'),
        ]
        
        for pattern, entity_type in entity_patterns:
            if re.search(pattern, analysis, re.IGNORECASE):
                # Create general evidence for entity mentions
                evidence.append(VisualEvidence(
                    frame_id="multiple",
                    timestamp=grid_metadata.get("start_time", ""),
                    camera_id=grid_metadata.get("camera_id", ""),
                    description=f"{entity_type.title()} observed in analysis",
                    entity_type=entity_type,
                    confidence=0.7,
                ))
        
        return evidence
    
    def process_grid_result(
        self,
        chain_id: str,
        grid_id: str,
        model_response: str,
        grid_metadata: Dict[str, Any],
    ) -> Dict[str, Any]:
        """
        Process a single grid analysis result.
        
        Args:
            chain_id: Reasoning chain ID.
            grid_id: Grid identifier.
            model_response: PHI model response.
            grid_metadata: Grid metadata.
            
        Returns:
            Processing result dict.
        """
        chain = self.active_chains.get(chain_id)
        if not chain:
            return {"error": f"Chain {chain_id} not found"}
        
        # Parse response
        analysis, evidence, updated_state = self.parse_analysis_response(
            model_response,
            chain,
            grid_metadata,
        )
        
        # Add step to chain
        chain.add_step(
            step_number=len(chain.steps) + 1,
            grid_id=grid_id,
            analysis=analysis,
            new_evidence=evidence,
            updated_state=updated_state,
        )
        
        # Check if reasoning is complete
        completeness = self._assess_completeness(chain, analysis)
        chain.is_complete = completeness["is_complete"]
        chain.needs_more_data = completeness["needs_more_data"]
        chain.confidence = completeness["confidence"]
        
        return {
            "chain_id": chain_id,
            "step_number": len(chain.steps),
            "analysis": analysis,
            "evidence_count": len(evidence),
            "state_summary": updated_state,
            "is_complete": chain.is_complete,
            "needs_more_data": chain.needs_more_data,
            "confidence": chain.confidence,
        }
    
    def _assess_completeness(
        self,
        chain: ReasoningChain,
        latest_analysis: str,
    ) -> Dict[str, Any]:
        """Assess whether reasoning chain is complete."""
        # Keywords indicating completion
        complete_indicators = [
            "in conclusion", "to summarize", "the answer is",
            "based on the analysis", "i can confirm",
        ]
        
        # Keywords indicating need for more data
        more_data_indicators = [
            "cannot determine", "need more frames", "unclear",
            "not visible", "cannot see", "insufficient",
        ]
        
        latest_lower = latest_analysis.lower()
        
        is_complete = any(ind in latest_lower for ind in complete_indicators)
        needs_more = any(ind in latest_lower for ind in more_data_indicators)
        
        # Calculate confidence based on evidence
        evidence_confidence = min(1.0, len(chain.evidence) * 0.15)
        
        # Boost confidence if complete indicators found
        if is_complete:
            evidence_confidence = min(1.0, evidence_confidence + 0.3)
        
        return {
            "is_complete": is_complete and not needs_more,
            "needs_more_data": needs_more,
            "confidence": evidence_confidence,
        }
    
    def finalize_chain(
        self,
        chain_id: str,
        final_conclusions: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """
        Finalize a reasoning chain and generate conclusions.
        
        Args:
            chain_id: Chain to finalize.
            final_conclusions: Optional explicit conclusions.
            
        Returns:
            Final chain summary.
        """
        chain = self.active_chains.get(chain_id)
        if not chain:
            return {"error": f"Chain {chain_id} not found"}
        
        # Set conclusions
        if final_conclusions:
            chain.conclusions = final_conclusions
        else:
            # Generate conclusions from state summary
            chain.conclusions = [chain.state_summary]
        
        chain.is_complete = True
        
        # Convert evidence to memory entries
        memory_entries = self._evidence_to_memory(chain)
        
        # Clean up
        result = chain.to_dict()
        result["memory_entries"] = len(memory_entries)
        
        del self.active_chains[chain_id]
        
        return result
    
    def _evidence_to_memory(self, chain: ReasoningChain) -> List[VisualMemoryEntry]:
        """Convert chain evidence to visual memory entries."""
        from ..state.global_state import get_global_state
        
        global_state = get_global_state()
        entries = []
        
        for evidence in chain.evidence:
            # Determine priority based on confidence
            if evidence.confidence >= 0.9:
                priority = MemoryPriority.HIGH
            elif evidence.confidence >= 0.7:
                priority = MemoryPriority.NORMAL
            else:
                priority = MemoryPriority.LOW
            
            # Create memory entry
            entry = VisualMemoryEntry(
                timestamp=evidence.timestamp or datetime.now().isoformat(),
                cluster_id="",  # Will be set when adding
                camera_id=evidence.camera_id,
                frame_id=evidence.frame_id,
                description=evidence.description,
                entities=[evidence.entity_type] if evidence.entity_type else [],
                event_tokens=[chain.chain_id],
                confidence=evidence.confidence,
                priority=priority,
            )
            entries.append(entry)
        
        return entries
    
    def get_chain_status(self, chain_id: str) -> Optional[Dict[str, Any]]:
        """Get status of a reasoning chain."""
        chain = self.active_chains.get(chain_id)
        if chain:
            return {
                "chain_id": chain_id,
                "mode": chain.mode.value,
                "steps_completed": len(chain.steps),
                "evidence_count": len(chain.evidence),
                "is_complete": chain.is_complete,
                "confidence": chain.confidence,
            }
        return None
