"""
q_agent.py — Compatibility shim.
The real Q-agent lives in agents.py (TabularQLearningAgent).
This module re-exports it for any code that imports from q_agent directly.
"""
from agents import TabularQLearningAgent as QAgent

__all__ = ["QAgent"]
