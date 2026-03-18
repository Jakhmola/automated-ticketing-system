from __future__ import annotations
from typing import Any, Dict, List
import logging
from datetime import datetime
from .review.approve import loop_approve
from .review.reject import loop_reject
from .review.edit import loop_edit
from .review_types import (
    ApprovalInfoExtraction,
    RejectionInfoExtraction,
    EditInfoExtraction,
)
from app.models.ticket import ReviewComment

class ReviewBranchMixin:
    logger: logging.Logger

    # Host must provide:
    #  - _normalize_ticket_id_in_text(text) -> Optional[str]
    #  - _lookup_ticket(ticket_id) -> Optional[Ticket]
    #  - _llm() -> ChatModel (when available)
    #  - _generate_review_summary(action, context, ticket) -> str
    #  - _append_memory(review_comment)
    #  - processor (TicketProcessor with load_tickets/save_tickets)

    def node_review_dispatcher(self, state: Dict[str, Any]) -> Dict[str, Any]:
        self.logger.info("🔀 NODE_REVIEW_DISPATCHER START: action=%s ticket_id=%s", state.get("action"), state.get("ticket_id"))
        # Indicate we're being called from the LangGraph node so the dispatcher can set route_to
        state["_dispatch_mode"] = "graph"
        result_state = self.node_review_action_dispatcher(state)
        self.logger.info(
            "🔀 NODE_REVIEW_DISPATCHER RESULT: route_to=%s next_expected=%s",
            result_state.get("route_to"), result_state.get("next_expected")
        )
        return result_state

    def node_review_action_dispatcher(self, state: Dict[str, Any]) -> Dict[str, Any]:
        ticket_id = state.get("ticket_id")
        action = state.get("action")
        self.logger.info(
            "🎯 NODE_REVIEW_ACTION_DISPATCHER START: ticket=%s action=%s message='%s'",
            ticket_id,
            action,
            (state.get("message", "") or "")[:100],
        )

        # Try to infer ticket from message if not provided
        if not ticket_id:
            maybe = self._normalize_ticket_id_in_text(state.get("message", ""))
            if maybe:
                ticket_id = maybe
                state["ticket_id"] = ticket_id

        # If we have a ticket but no action yet, prompt the user with choices
        if ticket_id and not action:
            t = self._lookup_ticket(ticket_id)
            if not t:
                state.update({"response": f"Ticket {ticket_id} not found.", "type": "error"})
                return state
            if t.status != "needs-review":
                state.update({
                    "response": f"Ticket {ticket_id} is not in review status (current status: {t.status}).",
                    "type": "error",
                })
                return state
            preview = (t.description or "").strip()
            if len(preview) > 200:
                preview = preview[:200] + "..."
            lines = [
                f"📝 Ticket {ticket_id} needs your review:",
                f"“{preview}”",
                "",
                "Choose an action: Approve, Edit, or Reject.",
                "Reply with 'Approve TICKET-####', 'Edit TICKET-####', or 'Reject TICKET-####'.",
            ]
            state.update({
                "response": "\n".join(lines),
                "type": "review_prompt",
                "tickets": [t.to_dict()],
                "next_expected": None,
            })
            return state

        # Need both action and ticket
        if not ticket_id or not action:
            state.update({
                "response": "Please specify the action (approve/reject/edit) and ticket number (e.g., approve TICKET-0001).",
                "type": "clarification_needed",
            })
            return state

        # Validate ticket and status
        t = self._lookup_ticket(ticket_id)
        if not t:
            state.update({"response": f"Ticket {ticket_id} not found.", "type": "error"})
            return state
        if t.status != "needs-review":
            state.update({
                "response": f"Ticket {ticket_id} is not in review status (current status: {t.status}).",
                "type": "error",
            })
            return state

        # Initialize review state
        state.update({
            "review_action_type": action,
            "review_context": {action: {}},
            "conversation_turn": 1,
            "original_ticket_data": t.to_dict(),
        })
        self.logger.info("🎯 DISPATCH INIT: action=%s ticket=%s turn=%s", action, ticket_id, 1)

        # Detect direct comment flow (UI sends comment with action+ticket but no explicit command keywords)
        ml = (state.get("message", "") or "").lower()
        is_comment_flow = all(k not in ml for k in ("approve", "reject", "edit")) and bool(state.get("message"))

        # Prepare per-action message trimming
        trimmed_message = state.get("message", "")
        if f"{action} {ticket_id}" in trimmed_message:
            trimmed_message = trimmed_message.replace(f"{action} {ticket_id}", "").strip()

        # Graph mode: set route_to and return state for the graph to continue
        if state.get("_dispatch_mode") == "graph":
            if is_comment_flow:
                self.logger.info("🗒️ ROUTE: direct comment flow detected -> comment_validation")
                state["route_to"] = "comment_validation"
                return state
            if action == "approve":
                self.logger.info("🛣️ ROUTE: approve -> approve_loop")
                state["route_to"] = "approve_loop"
                state["message"] = trimmed_message or "I want to approve this ticket"
                return state
            if action == "reject":
                self.logger.info("🛣️ ROUTE: reject -> reject_loop")
                state["route_to"] = "reject_loop"
                state["message"] = trimmed_message
                return state
            if action == "edit":
                self.logger.info("🛣️ ROUTE: edit -> edit_loop")
                state["route_to"] = "edit_loop"
                state["message"] = trimmed_message or "I want to edit this ticket"
                return state
            state.update({"response": f"Unknown action: {action}", "type": "error"})
            return state

        # If not in graph mode, treat as error to encourage graph usage
        state.update({"response": "Internal routing error: dispatcher not in graph mode.", "type": "error"})
        return state

    def node_approve_loop(self, state: Dict[str, Any]) -> Dict[str, Any]:
        return loop_approve(self, state)

    def node_reject_loop(self, state: Dict[str, Any]) -> Dict[str, Any]:
        return loop_reject(self, state)

    def node_edit_loop(self, state: Dict[str, Any]) -> Dict[str, Any]:
        return loop_edit(self, state)

    # ---------- Review Workflow LLM Helpers ----------
    def _extract_approval_info(self, state: Dict[str, Any]) -> ApprovalInfoExtraction:
        text = state.get("message", "")
        existing_context = state.get("review_context", {}).get("approve", {})

        if not getattr(self, "has_llm", False):
            enhanced_context = existing_context.copy() if existing_context else {}
            text_lower = text.lower()
            if not enhanced_context.get("what_changed") and any(
                word in text_lower for word in [
                    "fixed",
                    "changed",
                    "updated",
                    "modified",
                    "resolved",
                    "implemented",
                ]
            ):
                enhanced_context["what_changed"] = text
            if not enhanced_context.get("why_changed") and any(
                word in text_lower for word in ["because", "due to", "reason", "cause", "since"]
            ):
                enhanced_context["why_changed"] = text
            if not enhanced_context.get("steps_taken") and any(
                word in text_lower for word in ["step", "action", "did", "performed", "executed"]
            ):
                enhanced_context["steps_taken"] = text
            required_fields = ["what_changed", "why_changed", "steps_taken"]
            missing = [field for field in required_fields if not enhanced_context.get(field)]
            questions: List[str] = []
            if "what_changed" in missing:
                questions.append("What specific changes were made to resolve this issue?")
            if "why_changed" in missing:
                questions.append("Why was this approach chosen to fix the problem?")
            if "steps_taken" in missing:
                questions.append("What steps did you take to implement the solution?")
            missing_fields = [field for field in required_fields if not enhanced_context.get(field)]
            self.logger.info(
                "_extract_approval_info[fallback]: missing=%d fields=%s",
                len(missing_fields),
                missing_fields,
            )
            return ApprovalInfoExtraction(
                what_changed=enhanced_context.get("what_changed", ""),
                why_changed=enhanced_context.get("why_changed", ""),
                steps_taken=enhanced_context.get("steps_taken", ""),
                missing_required_info=missing_fields,
                follow_up_questions=questions[:2],
            )

        # LLM path
        context_parts: List[str] = []
        if existing_context:
            if existing_context.get("what_changed"):
                context_parts.append(f"What changed: {existing_context['what_changed']}")
            if existing_context.get("why_changed"):
                context_parts.append(f"Why changed: {existing_context['why_changed']}")
            if existing_context.get("steps_taken"):
                context_parts.append(f"Steps taken: {existing_context['steps_taken']}")
        context_text = "\n".join(context_parts) if context_parts else "No previous context"

        try:
            from langchain_core.prompts import ChatPromptTemplate  # type: ignore
            chain = ChatPromptTemplate.from_messages([
                ("system", (
                    """
                    You are an IT tickets information extraction assistant. Extract information from user messages required for approval purposes.
                    
                    REQUIRED FIELDS for approval:
                    - what_changed: Specific technical changes made to resolve the issue
                    - why_changed: Reasoning/justification for the chosen solution approach
                    - steps_taken: Detailed implementation steps taken to fix the issue
                    
                    Extract and combine information from the user message with existing context.
                    Make sure information is provided by the user, your job is to extract info and not make assumptions.
                    You can ask user clarifying questions if needed.
                    
                    Output JSON with:
                    - what_changed: Technical description of changes made
                    - why_changed: Explanation of reasoning behind the solution
                    - steps_taken: Step-by-step actions taken
                    - missing_required_info: List of still-missing required fields
                    - follow_up_questions: Specific questions to gather missing info (max 2)
                    Do not include any boolean completion flag.
                    
                    Be specific in follow-up questions. Focus on technical details.
                    """.strip()
                )),
                ("user", "Previous context:\n{context}\n\nNew message: {input}")
            ]) | self._llm().with_structured_output(ApprovalInfoExtraction)  # type: ignore[attr-defined]
            result = chain.invoke({"context": context_text, "input": text})  # type: ignore
            self.logger.info("_extract_approval_info[llm]: missing=%s", len(getattr(result, "missing_required_info", []) or []))
            return result  # type: ignore[return-value]
        except Exception as e:
            self.logger.warning("_extract_approval_info failed: %s, using fallback", e)
            return ApprovalInfoExtraction(
                missing_required_info=["what_changed", "why_changed", "steps_taken"],
                follow_up_questions=["Could you provide more details about what was changed and why?"]
            )

    def _extract_rejection_info(self, state: Dict[str, Any]) -> RejectionInfoExtraction:
        text = state.get("message", "")
        existing_context = state.get("review_context", {}).get("reject", {})

        if not getattr(self, "has_llm", False):
            enhanced_context = existing_context.copy() if existing_context else {}
            if text and len(text.strip()) > 10:
                enhanced_context["rejection_reason"] = text
            missing = ["rejection_reason"] if not enhanced_context.get("rejection_reason") else []
            self.logger.info("_extract_rejection_info[fallback]: missing=%d", len(missing))
            questions: List[str] = []
            if "rejection_reason" in missing:
                questions.append("Please provide a detailed reason for rejecting this ticket.")
            return RejectionInfoExtraction(
                rejection_reason=enhanced_context.get("rejection_reason", ""),
                missing_required_info=missing,
                follow_up_questions=questions
            )

        context_parts: List[str] = []
        if existing_context:
            if existing_context.get("rejection_reason"):
                context_parts.append(f"Rejection reason: {existing_context['rejection_reason']}")
            if existing_context.get("additional_context"):
                context_parts.append(f"Additional context: {existing_context['additional_context']}")
        context_text = "\n".join(context_parts) if context_parts else "No previous context"

        try:
            from langchain_core.prompts import ChatPromptTemplate  # type: ignore
            chain = ChatPromptTemplate.from_messages([
                ("system", (
                    """                 
                    You are an IT tickets information extraction assistant. Extract information from user messages required for ticket rejection purposes.

                    REQUIRED (single field for gating):
                    - rejection_reason: A concise reason for rejection derived from the user's input (message + context when needed).
                        If you cannot determine a reason from the conversation, leave it empty.
                    
                    Extract and combine information from the user message with existing context.
                    Make sure information is provided by the user, your job is to extract info and not make assumptions.
                    You can ask user clarifying questions if needed.

                    Output strict JSON with:
                    - rejection_reason: Return null if no reason is explicitly provided by the user
                    - missing_required_info: ["rejection_reason"] if you cannot determine a reason from the conversation, else []
                    - follow_up_questions: One focused question to elicit the reason when missing (max 1)
                    """.strip()
                )),
                ("user", "Previous context:\n{context}\n\nNew message: {input}")
            ]) | self._llm().with_structured_output(RejectionInfoExtraction)  # type: ignore[attr-defined]
            result = chain.invoke({"context": context_text, "input": text})  # type: ignore
            self.logger.info("_extract_rejection_info[llm]: missing=%s", len(getattr(result, "missing_required_info", []) or []))
            return result  # type: ignore[return-value]
        except Exception as e:
            self.logger.warning("_extract_rejection_info failed: %s, using fallback", e)
            return RejectionInfoExtraction(
                missing_required_info=["rejection_reason"],
                follow_up_questions=["Please provide a detailed reason for rejecting this ticket."]
            )

    def _extract_edit_info(self, state: Dict[str, Any]) -> EditInfoExtraction:
        text = state.get("message", "")
        existing_context = state.get("review_context", {}).get("edit", {})

        if not getattr(self, "has_llm", False):
            enhanced_context = existing_context.copy() if existing_context else {}
            text_lower = text.lower()
            if any(word in text_lower for word in ["description", "desc"]):
                enhanced_context["field_to_edit"] = "description"
            elif any(word in text_lower for word in ["severity", "priority"]):
                enhanced_context["field_to_edit"] = "severity"
            elif any(word in text_lower for word in ["system", "affected"]):
                enhanced_context["field_to_edit"] = "affected_system"
            elif any(word in text_lower for word in ["type", "issue_type"]):
                enhanced_context["field_to_edit"] = "issue_type"
            required_fields = ["field_to_edit", "new_value", "edit_reason"]
            # Treat empty string or None as missing for edit_reason
            def is_missing(k: str) -> bool:
                v = enhanced_context.get(k)
                if k == "edit_reason":
                    return v is None or (isinstance(v, str) and not v.strip())
                return not v
            missing = [field for field in required_fields if is_missing(field)]
            self.logger.info("_extract_edit_info[fallback]: missing=%d fields=%s", len(missing), missing)
            questions: List[str] = []
            if "field_to_edit" in missing:
                questions.append(
                    "Which field would you like to edit? (description, severity, affected_system, issue_type)"
                )
            if "new_value" in missing:
                questions.append("What should the new value be?")
            if "edit_reason" in missing:
                questions.append("Why is this change needed?")
            return EditInfoExtraction(
                field_to_edit=enhanced_context.get("field_to_edit", ""),
                new_value=enhanced_context.get("new_value", ""),
                edit_reason=enhanced_context.get("edit_reason"),
                missing_required_info=missing,
                is_valid_edit=len(missing) == 0,
                follow_up_questions=questions[:2],
            )

        context_parts: List[str] = []
        if existing_context:
            if existing_context.get("field_to_edit"):
                context_parts.append(f"Field to edit: {existing_context['field_to_edit']}")
            if existing_context.get("new_value"):
                context_parts.append(f"New value: {existing_context['new_value']}")
            if existing_context.get("edit_reason"):
                context_parts.append(f"Edit reason: {existing_context['edit_reason']}")
            if existing_context.get("fields_modified"):
                context_parts.append(f"Fields modified: {existing_context['fields_modified']}")
        context_text = "\n".join(context_parts) if context_parts else "No previous context"

        try:
            from langchain_core.prompts import ChatPromptTemplate  # type: ignore
            chain = ChatPromptTemplate.from_messages([
                ("system", (
                    """
                    You are an IT tickets information extraction assistant. Extract information from user messages required for editing purposes.
                    
                    EDITABLE FIELDS (allowed values where applicable):
                    - description: Ticket description/details
                    - severity: one of [Low, Medium, High, Critical]
                    - affected_system: one of [CRM, ERP, Email System, Database, Network, Web Portal, Mobile App, API, Authentication Service, Reporting Module]
                    - issue_type: one of [Bug, Incident, Service Request, Change, Outage, Feature Request]
                    
                    REQUIRED FIELDS:
                    - field_to_edit: Which single ticket field to modify (from the list above)
                    - new_value: New value for that field (must be one of the allowed values when applicable)
                    - edit_reason: Short justification for the change 
                    
                    Extract and combine information from the user message with existing context.
                    Make sure information is provided by the user, your job is to extract info and not make assumptions.
                    You can ask user clarifying questions if needed.
                    
                    Output strict JSON with keys:
                    - field_to_edit
                    - new_value
                    - edit_reason: Return null if no reason is explicitly provided by the user
                    - fields_modified: {{}}  (leave empty; compatibility)
                    - missing_required_info: [list of any missing among the three required fields]
                    - follow_up_questions: (max 2) direct, concise questions to gather missing info or request a valid value
                    - is_valid_edit: true only if all three fields are present AND new_value is valid for the chosen field
                    
                    Validate that field names and values are appropriate. If new_value is not allowed for the chosen field, set is_valid_edit=false and include a follow_up_question requesting a valid value.
                    """.strip()
                )),
                ("user", "Previous context:\n{context}\n\nNew message: {input}")
            ]) | self._llm().with_structured_output(EditInfoExtraction)  # type: ignore[attr-defined]
            result = chain.invoke({"context": context_text, "input": text})  # type: ignore
            self.logger.info("_extract_edit_info[llm]: valid=%s missing=%s", getattr(result, "is_valid_edit", None), len(getattr(result, "missing_required_info", []) or []))
            return result  # type: ignore[return-value]
        except Exception as e:
            self.logger.warning("_extract_edit_info failed: %s, using fallback", e)
            return EditInfoExtraction(
                missing_required_info=["field_to_edit", "new_value", "edit_reason"],
                is_valid_edit=False,
                follow_up_questions=["Which field would you like to edit and what should the new value be?"]
            )

    def _generate_approval_progress(self, context: Dict[str, Any]) -> str:
        # Prefer authoritative gating list if available
        required = [
            ("what_changed", "📝 What Changed"),
            ("why_changed", "🤔 Why Changed"),
            ("steps_taken", "👣 Steps Taken"),
        ]

        missing = context.get("missing_required_info") or []
        progress_items: List[str] = []
        completed_count = 0
        for key, label in required:
            if missing:
                if key in missing:
                    progress_items.append(f"⭕ {label}")
                else:
                    progress_items.append(f"✅ {label}")
                    completed_count += 1
            else:
                # Fallback to value presence when missing list not available
                value = context.get(key)
                if value and len(str(value).strip()) > 0:
                    progress_items.append(f"✅ {label}")
                    completed_count += 1
                else:
                    progress_items.append(f"⭕ {label}")

        total = len(required)
        percentage = (completed_count / total) * 100
        bar = "▓" * (completed_count * 2) + "░" * ((total - completed_count) * 2)
        return f"📋 Approval Progress [{bar}] {completed_count}/{total} ({percentage:.0f}%)\n" + " | ".join(progress_items)

    def _generate_edit_progress(self, context: Dict[str, Any]) -> str:
        current: List[str] = []
        current.append(f"✅ Field: {context['field_to_edit']}") if context.get("field_to_edit") else current.append("⭕ Field to edit")
        current.append(f"✅ New value: {context['new_value']}") if context.get("new_value") else current.append("⭕ New value")
        current.append("✅ Reason provided") if context.get("edit_reason") else current.append("⭕ Edit reason")
        progress_text = "📋 Current Edit: " + " | ".join(current)
        if context.get("fields_modified"):
            modified_fields = list(context["fields_modified"].keys())
            progress_text += f"\n🔧 Modified fields: {', '.join(modified_fields)}"
        return progress_text

    def _finalize_approval(self, state: Dict[str, Any]) -> Dict[str, Any]:
        ticket_id = state.get("ticket_id")
        approve_context = state.get("review_context", {}).get("approve", {})
        user = state.get("user", "anonymous")
        t = self._lookup_ticket(ticket_id)  # type: ignore[attr-defined]
        if not t:
            state.update({"response": f"Error: Ticket {ticket_id} not found.", "type": "error"})
            return state
        summary = self._generate_review_summary("approve", approve_context, t)  # type: ignore[attr-defined]
        rc = ReviewComment(
            summary=summary,
            resolution_steps=approve_context.get("steps_taken", ""),
            ticket_id=ticket_id,
            user=user,
            timestamp=datetime.now().isoformat(),
            action="approve",
        )
        tickets = self.processor.load_tickets()  # type: ignore[attr-defined]
        for ticket in tickets:
            if ticket.ticket_no == ticket_id:
                ticket.status = "approved"
                ticket.updated_at = datetime.now().isoformat()
                ticket.last_review_summary = summary
                ticket.last_resolution_steps = approve_context.get("steps_taken", "")
                ticket.last_review_action = "approve"
                ticket.last_reviewed_by = user
                ticket.last_reviewed_at = datetime.now().isoformat()
                break
        self.processor.save_tickets(tickets)  # type: ignore[attr-defined]
        self._append_memory(rc)  # type: ignore[attr-defined]
        confirmation = [
            f"✅ Ticket {ticket_id} APPROVED",
            "",
            f"What Changed: {approve_context.get('what_changed', 'Not specified')}",
            f"Why Changed: {approve_context.get('why_changed', 'Not specified')}",
            f"Steps Taken: {approve_context.get('steps_taken', 'Not specified')}",
            "",
            "The approval has been recorded and the ticket is now marked as approved.",
        ]
        state.update({
            "response": "\n".join(confirmation),
            "type": "approval_completed",
            "next_expected": None,
            "review_context": {},
            "conversation_turn": 0,
            "tickets": [t.to_dict()] if t else None,
        })
        self.logger.info("_finalize_approval: completed for %s by %s", ticket_id, user)
        return state

    def _finalize_rejection(self, state: Dict[str, Any]) -> Dict[str, Any]:
        ticket_id = state.get("ticket_id")
        reject_context = state.get("review_context", {}).get("reject", {})
        user = state.get("user", "anonymous")
        t = self._lookup_ticket(ticket_id)  # type: ignore[attr-defined]
        if not t:
            state.update({"response": f"Error: Ticket {ticket_id} not found.", "type": "error"})
            return state
        # Normalize reason: handle None/empty gracefully
        raw_reason = reject_context.get("rejection_reason")
        reason = (raw_reason if isinstance(raw_reason, str) else "")
        reason = (reason or "Not specified").strip()
        desc_snippet = (t.description or "").strip()
        if len(desc_snippet) > 200:
            desc_snippet = desc_snippet[:200] + "..."
        summary = f"Rejected ticket {ticket_id}. Reason: {reason}. Description: {desc_snippet}"
        rc = ReviewComment(
            summary=summary,
            resolution_steps="",
            ticket_id=ticket_id,
            user=user,
            timestamp=datetime.now().isoformat(),
            action="reject",
        )
        tickets = self.processor.load_tickets()  # type: ignore[attr-defined]
        for ticket in tickets:
            if ticket.ticket_no == ticket_id:
                ticket.status = "rejected"
                ticket.updated_at = datetime.now().isoformat()
                ticket.last_review_summary = reason
                ticket.last_resolution_steps = ""
                ticket.last_review_action = "reject"
                ticket.last_reviewed_by = user
                ticket.last_reviewed_at = datetime.now().isoformat()
                break
        self.processor.save_tickets(tickets)  # type: ignore[attr-defined]
        self._append_memory(rc)  # type: ignore[attr-defined]
        shown_reason = (reject_context.get('rejection_reason') or 'Not specified')
        confirmation = [
            f"❌ Ticket {ticket_id} REJECTED",
            "",
            f"Rejection Reason: {shown_reason}",
        ]
        if reject_context.get("additional_context"):
            confirmation.append(f"Additional Context: {reject_context['additional_context']}")
        confirmation.extend(["", "The ticket has been rejected and marked as rejected."])
        state.update({
            "response": "\n".join(confirmation),
            "type": "rejection_completed",
            "next_expected": None,
            "review_context": {},
            "conversation_turn": 0,
            "tickets": [t.to_dict()] if t else None,
        })
        self.logger.info("_finalize_rejection: completed for %s by %s", ticket_id, user)
        return state

    def _finalize_edit(self, state: Dict[str, Any]) -> Dict[str, Any]:
        ticket_id = state.get("ticket_id")
        edit_context = state.get("review_context", {}).get("edit", {})
        user = state.get("user", "anonymous")
        t = self._lookup_ticket(ticket_id)  # type: ignore[attr-defined]
        if not t:
            state.update({"response": f"Error: Ticket {ticket_id} not found.", "type": "error"})
            return state
        fields_modified = edit_context.get("fields_modified", {})
        if not fields_modified:
            state.update({"response": "No edits were made to the ticket.", "type": "edit_cancelled"})
            return state
        tickets = self.processor.load_tickets()  # type: ignore[attr-defined]
        for ticket in tickets:
            if ticket.ticket_no == ticket_id:
                for field, edit_data in fields_modified.items():
                    new_value = edit_data["new_value"]
                    if hasattr(ticket, field):
                        setattr(ticket, field, new_value)
                ticket.status = "open"
                ticket.updated_at = datetime.now().isoformat()
                edit_summary = f"Edited fields: {', '.join(fields_modified.keys())}"
                ticket.last_review_summary = edit_summary
                ticket.last_review_action = "edit"
                ticket.last_reviewed_by = user
                ticket.last_reviewed_at = datetime.now().isoformat()
                edit_details: List[str] = []
                for field, edit_data in fields_modified.items():
                    edit_details.append(f"{field}: {edit_data['new_value']} (Reason: {edit_data['reason']})")
                ticket.last_resolution_steps = "; ".join(edit_details)
                break
        summary = self._generate_review_summary("edit", edit_context, t)  # type: ignore[attr-defined]
        rc = ReviewComment(
            summary=summary,
            resolution_steps="; ".join([f"{k}: {v['new_value']}" for k, v in fields_modified.items()]),
            ticket_id=ticket_id,
            user=user,
            timestamp=datetime.now().isoformat(),
            action="edit",
        )
        self.processor.save_tickets(tickets)  # type: ignore[attr-defined]
        self._append_memory(rc)  # type: ignore[attr-defined]
        confirmation: List[str] = [f"✏️ Ticket {ticket_id} EDITED", "", "Changes Made:"]
        for field, edit_data in fields_modified.items():
            confirmation.append(f"• {field.replace('_', ' ').title()}: {edit_data['new_value']}")
            confirmation.append(f"  Reason: {edit_data['reason']}")
        confirmation.extend(["", "The ticket has been updated and reopened for processing."])
        state.update({
            "response": "\n".join(confirmation),
            "type": "edit_completed",
            "next_expected": None,
            "review_context": {},
            "conversation_turn": 0,
            "tickets": [t.to_dict()] if t else None,
        })
        self.logger.info("_finalize_edit: completed for %s by %s, modified %s", ticket_id, user, list(fields_modified.keys()))
        return state
