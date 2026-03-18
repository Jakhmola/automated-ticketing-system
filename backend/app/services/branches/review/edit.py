from __future__ import annotations
from typing import Any, Dict, List
from datetime import datetime

from ..review_types import EditInfoExtraction


def loop_edit(self, state: Dict[str, Any]) -> Dict[str, Any]:
    message = (state.get("message", "") or "").strip()
    if message.lower() in ["cancel", "abort", "stop", "quit", "back"]:
        state.update({
            "response": "❌ Edit process cancelled.",
            "type": "review_cancelled",
            "next_expected": None,
            "review_context": {},
            "conversation_turn": 0
        })
        return state

    edit_context = state.get("review_context", {}).get("edit", {})
    # 'done' is no longer required when all info is present; keep as a manual finalize if staged
    if message.lower() in ["done", "finish", "complete"] and edit_context.get("field_to_edit") and edit_context.get("new_value") and edit_context.get("edit_reason"):
        # attempt finalize with current staged values (after validation below)
        pass

    turn = state.get("conversation_turn", 0) + 1
    if turn > 5:
        state.update({
            "response": "❌ Maximum attempts reached (5). Please start the edit process again with 'edit TICKET-XXXX'.",
            "type": "review_cancelled",
            "next_expected": None,
            "review_context": {},
            "conversation_turn": 0
        })
        return state

    extraction_result: EditInfoExtraction = self._extract_edit_info(state)
    updated = False

    if extraction_result.field_to_edit and extraction_result.field_to_edit.strip():
        edit_context["field_to_edit"] = extraction_result.field_to_edit
        updated = True
    if extraction_result.new_value and extraction_result.new_value.strip():
        edit_context["new_value"] = extraction_result.new_value
        updated = True
    if extraction_result.edit_reason and extraction_result.edit_reason.strip():
        edit_context["edit_reason"] = extraction_result.edit_reason
        updated = True

    # Determine if all three required fields are present
    has_all = all([
        bool(edit_context.get("field_to_edit")),
        bool(edit_context.get("new_value")),
        bool(edit_context.get("edit_reason")),
    ])

    # If we have all info, validate and finalize immediately
    if has_all:
        field_raw = str(edit_context.get("field_to_edit", "")).strip()
        value_raw = str(edit_context.get("new_value", "")).strip()
        reason_val = edit_context.get("edit_reason")
        reason_raw = reason_val.strip() if isinstance(reason_val, str) else ""

        allowed_fields = {"description", "severity", "affected_system", "issue_type"}
        field_norm = field_raw.lower().replace(" ", "_")
        if field_norm not in allowed_fields:
            msg = (
                "Unsupported field. Choose one of: description, severity, affected_system, issue_type."
            )
            state.update({
                "response": f"❌ {msg}",
                "type": "edit_info_needed",
                "next_expected": "awaiting_edit_info",
            })
            return state

        # Normalize and validate value by field
        def title_words(s: str) -> str:
            return " ".join(w.capitalize() for w in s.split())

        valid = True
        error = ""
        value_out = value_raw

        if field_norm == "severity":
            allowed = {"low", "medium", "high", "critical"}
            v = value_raw.lower()
            if v not in allowed:
                valid = False
                error = "Severity must be one of: Low, Medium, High, Critical."
            else:
                value_out = v.capitalize()
        elif field_norm == "issue_type":
            allowed_long = {
                "bug",
                "incident",
                "service request",
                "change",
                "outage",
                "feature request",
            }
            v = value_raw.lower().strip()
            if v not in allowed_long:
                valid = False
                error = "Issue type must be one of: Bug, Incident, Service Request, Change, Outage, Feature Request."
            else:
                # Proper casing for multi-word values
                value_out = title_words(v)
        elif field_norm == "affected_system":
            allowed_sys = {
                "crm",
                "erp",
                "email system",
                "database",
                "network",
                "web portal",
                "mobile app",
                "api",
                "authentication service",
                "reporting module",
            }
            v = value_raw.lower().strip()
            if v not in allowed_sys:
                valid = False
                error = (
                    "Affected system must be one of: CRM, ERP, Email System, Database, Network, Web Portal, Mobile App, API, Authentication Service, Reporting Module."
                )
            else:
                value_out = title_words(v)
        elif field_norm == "description":
            if len(value_raw) < 10:
                valid = False
                error = "Description should be at least 10 characters."
            else:
                value_out = value_raw

        if not valid:
            state.update({
                "response": f"❌ Invalid value for {field_norm.replace('_',' ')}. {error}",
                "type": "edit_info_needed",
                "next_expected": "awaiting_edit_info",
            })
            return state

        # Build fields_modified and finalize
        edit_context["fields_modified"] = {
            field_norm: {
                "new_value": value_out,
                "reason": reason_raw,
                "modified_at": datetime.now().isoformat(),
            }
        }
        review_context = state.get("review_context", {})
        review_context["edit"] = edit_context
        state.update({"conversation_turn": turn, "review_context": review_context})
        return self._finalize_edit(state)

    review_context = state.get("review_context", {})
    review_context["edit"] = edit_context
    state.update({"conversation_turn": turn, "review_context": review_context})

    response_parts: List[str] = []
    if updated and turn > 1:
        response_parts.append("✅ Got it!")
    if extraction_result.follow_up_questions:
        if len(extraction_result.follow_up_questions) == 1:
            response_parts.append(f"❓ {extraction_result.follow_up_questions[0]}")
        else:
            response_parts.append("❓ I need more information:")
            for i, q in enumerate(extraction_result.follow_up_questions, 1):
                response_parts.append(f"  {i}. {q}")
    progress_text = self._generate_edit_progress(edit_context)
    response_parts.append("")
    response_parts.append(progress_text)
    response_parts.append(f"\n💡 Attempt {turn}/5 • Type 'cancel' to abort editing")
    state.update({
        "response": "\n".join(response_parts),
        "type": "edit_info_needed",
        "next_expected": "awaiting_edit_info"
    })
    return state
