from __future__ import annotations
from typing import Any, Dict

from ..review_types import ApprovalInfoExtraction


def loop_approve(self, state: Dict[str, Any]) -> Dict[str, Any]:
    message = state.get("message", "").strip()
    if message.lower() in ["cancel", "abort", "stop", "quit", "back"]:
        state.update({
            "response": "❌ Approval process cancelled.",
            "type": "review_cancelled",
            "next_expected": None,
            "review_context": {},
            "conversation_turn": 0
        })
        return state

    turn = state.get("conversation_turn", 0) + 1
    if turn > 5:
        state.update({
            "response": "❌ Maximum attempts reached (5). Please start the approval process again with 'approve TICKET-XXXX'.",
            "type": "review_cancelled",
            "next_expected": None,
            "review_context": {},
            "conversation_turn": 0
        })
        return state

    extraction_result: ApprovalInfoExtraction = self._extract_approval_info(state)
    approve_context = state.get("review_context", {}).get("approve", {})

    updated = False
    if extraction_result.what_changed and extraction_result.what_changed.strip():
        approve_context["what_changed"] = extraction_result.what_changed
        updated = True
    if extraction_result.why_changed and extraction_result.why_changed.strip():
        approve_context["why_changed"] = extraction_result.why_changed
        updated = True
    if extraction_result.steps_taken and extraction_result.steps_taken.strip():
        approve_context["steps_taken"] = extraction_result.steps_taken
        updated = True

    # Track exact gating in context so progress uses authoritative source
    approve_context["missing_required_info"] = list(getattr(extraction_result, "missing_required_info", []) or [])

    review_context = state.get("review_context", {})
    review_context["approve"] = approve_context
    state.update({"conversation_turn": turn, "review_context": review_context})

    # Finalize when no required info is missing
    if len(getattr(extraction_result, "missing_required_info", []) or []) == 0:
        return self._finalize_approval(state)

    response_parts = []
    if updated and turn > 1:
        response_parts.append("✅ Got it!")
    if extraction_result.follow_up_questions:
        if len(extraction_result.follow_up_questions) == 1:
            response_parts.append(f"❓ {extraction_result.follow_up_questions[0]}")
        else:
            response_parts.append("❓ I need a bit more information:")
            for i, q in enumerate(extraction_result.follow_up_questions, 1):
                response_parts.append(f"  {i}. {q}")
    progress_text = self._generate_approval_progress(approve_context)
    response_parts.append("")
    response_parts.append(progress_text)
    response_parts.append(f"\n💡 Attempt {turn}/5 • Type 'cancel' to abort approval")
    state.update({
        "response": "\n".join(response_parts),
        "type": "approval_info_needed",
        "next_expected": "awaiting_approval_info"
    })
    return state
