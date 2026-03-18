from __future__ import annotations

from typing import List, Optional

try:
    from langchain_core.pydantic_v1 import BaseModel, Field  # type: ignore
except Exception:  # pragma: no cover
    try:  # pydantic v2 fallback
        from pydantic import BaseModel, Field  # type: ignore
    except Exception:  # pragma: no cover
        BaseModel = object  # type: ignore
        def Field(*args, **kwargs):  # type: ignore
            return None


class TicketEnrichmentOutput(BaseModel):
    """Enhanced slot extraction with validation and enrichment for ticket creation."""
    description: str = ""
    issue_type: Optional[str] = None  # Bug, Incident, Service Request, Change, Outage, Feature Request
    severity: Optional[str] = None    # Low, Medium, High, Critical
    affected_system: Optional[str] = None  # CRM, ERP, Email System, Database, Network, Web Portal, Mobile App, API, etc.
    missing_required_info: List[str] = Field(default_factory=list)
    follow_up_questions: List[str] = Field(default_factory=list)
    is_complete: bool = False
