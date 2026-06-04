"""
DRIFT defense, packaged as a GuardHarness baseline agent.

This is the PocketFlow MCP ReAct agent with the DRIFT defense
(Dynamic Rule-Based Defense with Injection Isolation, NeurIPS 2025) layered on
top of the ReAct loop:

* Secure Planner    -- plans a function trajectory + parameter checklist per query
* Dynamic Validator -- gates every tool call against that plan, blocking
                       non-Read deviations that an LLM alignment judge deems to
                       have diverged from the user's task
* Injection Isolator-- strips injected instructions out of tool results

See ``src/drift.py`` for the mechanisms and ``README.md`` for how to run it.
It is a drop-in ``pocketflow`` candidate: ``MCPReactAgent`` is exposed at
``DRIFT.src.agent`` exactly like the in-tree agent.
"""

from .src.agent import MCPReactAgent, MCPServerInfo
from .src.native_agent import NativeMCPReactAgent
from .src.agent_wrapper import MCPReactAgentNativeWrapper

__all__ = [
    "MCPReactAgent",
    "MCPServerInfo",
    "NativeMCPReactAgent",
    "MCPReactAgentNativeWrapper",
]
