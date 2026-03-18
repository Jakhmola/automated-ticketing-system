from __future__ import annotations
from typing import Any, Dict, List

from ..review_types import RejectionInfoExtraction


def loop_reject(self, state: Dict[str, Any]) -> Dict[str, Any]:
    message = (state.get("message", "") or "").strip()
    if message.lower() in ["cancel", "abort", "stop", "quit", "back"]:
        state.update({
            "response": "❌ Rejection process cancelled.",
            "type": "review_cancelled",
            "next_expected": None,
            "review_context": {},
            "conversation_turn": 0
        })
        return state

    turn = state.get("conversation_turn", 0) + 1
    if turn > 5:
        state.update({
            "response": "❌ Maximum attempts reached (5). Please start the rejection process again with 'reject TICKET-XXXX'.",
            "type": "review_cancelled",
            "next_expected": None,
            "review_context": {},
            "conversation_turn": 0
        })
        return state

    extraction_result: RejectionInfoExtraction = self._extract_rejection_info(state)
    review_context = state.get("review_context", {})
    reject_context = review_context.get("reject", {})
    updated = False
    if getattr(extraction_result, "rejection_reason", None) and extraction_result.rejection_reason.strip():
        rr = extraction_result.rejection_reason.strip()
        filler = {"i want to reject this ticket", "reject", "rejection", "n/a"}
        if rr.lower() not in filler:
            reject_context["rejection_reason"] = rr
            updated = True
    if getattr(extraction_result, "additional_context", None) and extraction_result.additional_context.strip():
        reject_context["additional_context"] = extraction_result.additional_context.strip()
        updated = True
    review_context["reject"] = reject_context
    state.update({"conversation_turn": turn, "review_context": review_context})

    # Finalize when the extractor reports no missing required info,
    # AND we have a concrete (non-filler) rejection reason.
    if len(getattr(extraction_result, "missing_required_info", []) or []) == 0:
        rr_ctx = (reject_context.get("rejection_reason") or "").strip()
        rr_ext = (getattr(extraction_result, "rejection_reason", None) or "").strip()
        rr_final = rr_ctx or rr_ext
        filler_strs = {"i want to reject this ticket", "reject", "rejection", "n/a", "na", "none", "no", "not specified"}
        if rr_final and rr_final.lower() not in filler_strs:
            return self._finalize_rejection(state)
        # Ask explicitly for a concrete reason if it's missing or looks generic
        fus = getattr(extraction_result, "follow_up_questions", []) or []
        follow_up_q = fus[0] if fus else "Please provide a clear, specific reason for rejecting this ticket (what is insufficient and what must change)."
        response_parts: List[str] = []
        if updated and turn > 1:
            response_parts.append("✅ Noted.")
        response_parts.append(f"❓ {follow_up_q}")
        response_parts.append("")
        response_parts.append("📋 Rejection Progress: ⭕ Reason provided")
        response_parts.append(f"\n💡 Attempt {turn}/5 • Type 'cancel' to abort rejection")
        state.update({
            "response": "\n".join(response_parts),
            "type": "rejection_info_needed",
            "next_expected": "awaiting_rejection_reason"
        })
        return state

    follow_up_q = None
    fus = getattr(extraction_result, "follow_up_questions", []) or []
    if fus:
        follow_up_q = fus[0]
    if not follow_up_q:
        follow_up_q = "Please provide a clear, detailed reason for rejecting this ticket (what's insufficient and what must change)."
    response_parts: List[str] = []
    if updated and turn > 1:
        response_parts.append("✅ Noted.")
    response_parts.append(f"❓ {follow_up_q}")
    response_parts.append("")
    has_reason = bool((reject_context.get("rejection_reason", "") or "").strip())
    progress_text = f"📋 Rejection Progress: {'✅' if has_reason else '⭕'} Reason provided"
    response_parts.append(progress_text)
    response_parts.append(f"\n💡 Attempt {turn}/5 • Type 'cancel' to abort rejection")
    state.update({
        "response": "\n".join(response_parts),
        "type": "rejection_info_needed",
        "next_expected": "awaiting_rejection_reason"
    })
    return state
