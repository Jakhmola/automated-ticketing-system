from __future__ import annotations
from typing import Any, Dict, List, Optional, Literal, TypedDict

# Re-export or mirror the ConversationState TypedDict to avoid circular imports
class ConversationState(TypedDict, total=False):
    message: str
    user: str
    intent: Literal["qa", "create_ticket", "review_action", "unknown"]
    slots: Dict[str, Any]
    missing_slots: List[str]
    action: Optional[Literal["approve", "reject", "edit"]]
    ticket_id: Optional[str]
    comments: Optional[str]
    validation: Dict[str, Any]
    tickets: Optional[List[Dict[str, Any]]]
    response: str
    type: str
    next_expected: Optional[Literal[
        "awaiting_ticket_details",
        "awaiting_review_comment",
        "awaiting_approval_info",
        "awaiting_rejection_reason",
        "awaiting_edit_info",
    ]]
    ticket_context: Dict[str, Any]
    conversation_turn: int
    collected_info: List[str]
    review_action_type: Optional[Literal["approve", "reject", "edit"]]
    review_context: Dict[str, Any]
    original_ticket_data: Optional[Dict[str, Any]]
