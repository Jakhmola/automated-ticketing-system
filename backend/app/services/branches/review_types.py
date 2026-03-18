from __future__ import annotations

from typing import Dict, List, Optional

try:
    from langchain_core.pydantic_v1 import BaseModel, Field  # type: ignore
except Exception:  # pragma: no cover
    try:
        from pydantic import BaseModel, Field  # type: ignore
    except Exception:  # pragma: no cover
        BaseModel = object  # type: ignore
        def Field(*args, **kwargs):  # type: ignore
            return None


class ApprovalInfoExtraction(BaseModel):
    what_changed: str = ""
    why_changed: str = ""
    steps_taken: str = ""
    missing_required_info: List[str] = Field(default_factory=list)
    follow_up_questions: List[str] = Field(default_factory=list)


class RejectionInfoExtraction(BaseModel):
    # rejection_reason may be explicitly absent/unknown; allow None
    rejection_reason: Optional[str] = None
    # Keep additional_context optional for forward compatibility
    additional_context: Optional[str] = None
    missing_required_info: List[str] = Field(default_factory=list)
    follow_up_questions: List[str] = Field(default_factory=list)
    is_comprehensive: bool = False


class EditInfoExtraction(BaseModel):
    field_to_edit: str = ""
    new_value: str = ""
    edit_reason: Optional[str] = None
    fields_modified: Dict[str, Dict[str, str]] = Field(default_factory=dict)
    missing_required_info: List[str] = Field(default_factory=list)
    follow_up_questions: List[str] = Field(default_factory=list)
    is_valid_edit: bool = False


class ReviewActionSummary(BaseModel):
    action_summary: str = ""


class LLMCommentCheck(BaseModel):
    present_what: bool = False
    present_why: bool = False
    present_steps: bool = False
    placeholders: List[str] = Field(default_factory=list)
    reasons: List[str] = Field(default_factory=list)


class LLMExtractSummarySteps(BaseModel):
    summary: Optional[str] = None
    resolution_steps: Optional[str] = None


class CommentValidationOutput(BaseModel):
    valid: bool = False
    reasons: List[str] = Field(default_factory=list)
