from __future__ import annotations

from typing import Any, Dict, List, Literal

try:
    from langchain_core.pydantic_v1 import BaseModel, Field  # type: ignore
except Exception:  # pragma: no cover
    # Fallback minimal shims to avoid import errors in environments without langchain
    try:  # pydantic v2 fallback
        from pydantic import BaseModel, Field  # type: ignore
    except Exception:  # pragma: no cover
        BaseModel = object  # type: ignore
        def Field(*args, **kwargs):  # type: ignore
            return None


class QAToolCall(BaseModel):
    """Structured output for LLM to decide which tools to call for QA"""
    tools_needed: List[Literal[
        "list_by_status",
        "list_by_severity",
        "list_combined",
        "lookup_ticket",
        "list_all",
        "propose_fix",
        "next_steps",
        "general_answer",
    ]] = Field(default_factory=list)
    parameters: Dict[str, Any] = Field(default_factory=dict)
    reasoning: str = ""