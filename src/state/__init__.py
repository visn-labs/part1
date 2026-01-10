"""
State management module for Insights V2.

Provides session state management, global state objects, and
persistent memory across user interactions.
"""
from .session import SessionState, SessionManager
from .memory import VisualMemory, ConversationHistory, ShortTermMemory
from .global_state import GlobalState, get_global_state

__all__ = [
    "SessionState",
    "SessionManager", 
    "VisualMemory",
    "ConversationHistory",
    "ShortTermMemory",
    "GlobalState",
    "get_global_state",
]
