"""
LangGraph-based agent for /api/chat with intent routing, ticket creation,
review workflow, and Q&A. Falls back to deterministic logic when no API key.
"""
from __future__ import annotations

import os
import re
import json
import logging
from typing import Any, Dict, List, Optional, TypedDict, Literal
from datetime import datetime

from app.services.ticket_processor import TicketProcessor
from app.models.ticket import Ticket, ReviewComment
from app.services.branches.qa_branch import QABranchMixin
from app.services.branches.intent_router import IntentRouterMixin
from app.services.branches.review_branch import ReviewBranchMixin
from app.services.branches.ticket_creation_branch import TicketCreationBranchMixin

# LangChain / LangGraph (lazy import to allow running without deps during tests)
try:
    from langgraph.graph import StateGraph, END
    try:
        from langgraph.checkpoint import MemorySaver  # type: ignore
    except Exception:  # pragma: no cover
        MemorySaver = None  # type: ignore
    from langchain_core.pydantic_v1 import BaseModel, Field
    from langchain_core.prompts import ChatPromptTemplate
    from langchain_openai import ChatOpenAI
except Exception:  # pragma: no cover
    StateGraph = None  # type: ignore
    END = "__END__"  # type: ignore
    MemorySaver = None  # type: ignore
    BaseModel = object  # type: ignore
    Field = lambda *a, **k: None  # type: ignore
    ChatPromptTemplate = None  # type: ignore
    ChatOpenAI = None  # type: ignore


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
    next_expected: Optional[Literal["awaiting_ticket_details", "awaiting_review_comment", "awaiting_approval_info", "awaiting_rejection_reason", "awaiting_edit_info"]]
    # Enhanced ticket creation state
    ticket_context: Dict[str, Any]  # Store ongoing ticket creation context
    conversation_turn: int          # Track conversation turns for ticket creation
    collected_info: List[str]       # Track what info has been collected
    # Enhanced review workflow state
    review_action_type: Optional[Literal["approve", "reject", "edit"]]
    review_context: Dict[str, Any]  # Store review progress for each action
    original_ticket_data: Optional[Dict[str, Any]]  # For edit rollback/comparison


# Structured outputs for LLM nodes
class IntentRouterOutput(BaseModel):
    intent: Literal["qa", "create_ticket", "review_action", "unknown"]
    ticket_id: Optional[str] = None
    action: Optional[Literal["approve", "reject", "edit"]] = None


class SlotExtractionOutput(BaseModel):
    slots: Dict[str, Any] = Field(default_factory=dict)
    missing_slots: List[str] = Field(default_factory=list)


from app.services.branches.ticket_creation_types import TicketEnrichmentOutput  # type: ignore

# Import review-related structured models from centralized module to avoid duplication
from app.services.branches.review_types import (
    ApprovalInfoExtraction,
    RejectionInfoExtraction,
    EditInfoExtraction,
    ReviewActionSummary,
    LLMCommentCheck,
    LLMExtractSummarySteps,
    CommentValidationOutput,
)


class TicketCreationQuestionOutput(BaseModel):
    """Structured output for progressive questioning"""
    questions: List[str] = Field(default_factory=list)
    explanation: str = ""
    estimated_completion: str = ""  # "Almost done", "Need a few more details", etc.


from app.services.branches.qa_types import QAToolCall


# Review workflow structured outputs are imported from review_types


class AgenticChat(IntentRouterMixin, QABranchMixin, ReviewBranchMixin, TicketCreationBranchMixin):
    def __init__(self):
        self.logger = logging.getLogger("app.agent_graph")
        self.processor = TicketProcessor()
        self.has_llm = bool(os.getenv("OPENAI_API_KEY")) and ChatOpenAI is not None
        self.graph = None
        self.checkpointer = None
        if StateGraph is not None:
            # Initialize in-memory checkpointer if available
            if MemorySaver is not None:
                try:
                    self.checkpointer = MemorySaver()
                except Exception:
                    self.checkpointer = None
            self.graph = self._build_graph()
        # Expose structured output models for mixins
        try:
            # Allow mixins to reference via self.IntentRouterOutput, etc.
            self.IntentRouterOutput = IntentRouterOutput  # type: ignore[attr-defined]
        except Exception:
            pass
        self.logger.info("AgenticChat initialized (has_llm=%s, graph=%s)", self.has_llm, bool(self.graph))

    # Tool functions (pure Python)
    def _list_all(self) -> List[Ticket]:
        return self.processor.load_tickets()

    def _list_by_status(self, status: str) -> List[Ticket]:
        return self.processor.get_tickets_by_status(status)

    def _list_by_severity(self, severity: str) -> List[Ticket]:
        return self.processor.get_tickets_by_severity(severity)

    def _lookup_ticket(self, ticket_id: str) -> Optional[Ticket]:
        for t in self.processor.load_tickets():
            if t.ticket_no == ticket_id:
                return t
        return None

    def _append_memory(self, comment: ReviewComment) -> None:
        # delegate to ChatService-compatible writer
        memory_file = self.processor.memory_file
        import json
        try:
            with open(memory_file, 'r') as f:
                data = json.load(f)
        except FileNotFoundError:
            data = []
        data.append(comment.to_dict())
        with open(memory_file, 'w') as f:
            json.dump(data, f, indent=2)

    # LLM helpers (with fallbacks)
    def _llm(self):
        # temperature 0 for deterministic outputs
        model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
        self.logger.debug("Using LLM model: %s", model)
        return ChatOpenAI(model=model, temperature=0)  # type: ignore

    # ---------- Enhanced QA Tools (selective invocation) ----------
    # Implemented in QABranchMixin via MRO.

    def _normalize_ticket_id_in_text(self, text: str) -> Optional[str]:
        from app.services.utils.ticket_utils import normalize_ticket_id_in_text
        return normalize_ticket_id_in_text(text)

    # ---------- Review Workflow LLM Helpers ----------
    def _extract_approval_info(self, state: ConversationState) -> ApprovalInfoExtraction:
        # Delegate to mixin implementation for single source of truth
        return ReviewBranchMixin._extract_approval_info(self, state)  # type: ignore[arg-type]

    def _extract_rejection_info(self, state: ConversationState) -> RejectionInfoExtraction:
        # Delegate to mixin implementation
        return ReviewBranchMixin._extract_rejection_info(self, state)  # type: ignore[arg-type]

    def _extract_edit_info(self, state: ConversationState) -> EditInfoExtraction:
        # Delegate to mixin implementation
        return ReviewBranchMixin._extract_edit_info(self, state)  # type: ignore[arg-type]

    def _generate_review_summary(self, action: str, context: Dict[str, Any], ticket: Ticket) -> str:
        """Generate a comprehensive summary for review actions using LLM"""
        if not self.has_llm:
            # Fallback summaries
            if action == "approve":
                return f"Ticket {ticket.ticket_no} approved. Changes: {context.get('what_changed', 'Not specified')}"
            elif action == "reject":
                return f"Ticket {ticket.ticket_no} rejected. Reason: {context.get('rejection_reason', 'Not specified')}"
            elif action == "edit":
                return f"Ticket {ticket.ticket_no} edited. Modified: {context.get('fields_modified', 'Not specified')}"
            return f"Ticket {ticket.ticket_no} {action}ed."

        prompt = ChatPromptTemplate.from_messages([
            (
                "system",
                """
                Generate a professional, concise summary for a ticket review action.
                
                Include:
                - Action taken and ticket number
                - Key details of what was done
                - Important context or reasoning
                - Next steps if applicable
                
                Keep it under 200 characters and professional.
                """.strip(),
            ),
            ("user", "Action: {action}\nTicket: {ticket_info}\nContext: {context}")
        ])
        
        try:
            chain = prompt | self._llm().with_structured_output(ReviewActionSummary)  # type: ignore
            result = chain.invoke({
                "action": action,
                "ticket_info": f"{ticket.ticket_no}: {ticket.description[:100]}",
                "context": str(context)
            })  # type: ignore
            return result.action_summary[:200] if result.action_summary else f"Ticket {ticket.ticket_no} {action}ed."
        except Exception as e:
            self.logger.warning("_generate_review_summary failed: %s, using fallback", e)
            return f"Ticket {ticket.ticket_no} {action}ed."

    def _generate_approval_progress(self, context: Dict[str, Any]) -> str:
        return ReviewBranchMixin._generate_approval_progress(self, context)  # type: ignore[arg-type]

    def _generate_edit_progress(self, context: Dict[str, Any]) -> str:
        return ReviewBranchMixin._generate_edit_progress(self, context)  # type: ignore[arg-type]

    def _finalize_approval(self, state: ConversationState) -> ConversationState:
        return ReviewBranchMixin._finalize_approval(self, state)  # type: ignore[arg-type]

    def _finalize_rejection(self, state: ConversationState) -> ConversationState:
        return ReviewBranchMixin._finalize_rejection(self, state)  # type: ignore[arg-type]

    def _finalize_edit(self, state: ConversationState) -> ConversationState:
        return ReviewBranchMixin._finalize_edit(self, state)  # type: ignore[arg-type]

    def _intent_router(self, state: ConversationState) -> IntentRouterOutput:
        # Delegate to IntentRouterMixin to keep logic modularized
        return IntentRouterMixin._intent_router(self, state)

    # Ticket creation helpers are implemented in TicketCreationBranchMixin

    # Graph Node Functions

    def node_intent(self, state: ConversationState) -> ConversationState:
        """Intent routing node wrapper"""
        self.logger.info("🧭 NODE_INTENT START: message='%s' ticket_id=%s action=%s", 
                        state.get("message", "")[:100], state.get("ticket_id"), state.get("action"))
        
        intent_result = self._intent_router(state)
        
        # Update state with routing results
        state.update({
            "intent": intent_result.intent,
            "action": getattr(intent_result, "action", None),
            "ticket_id": getattr(intent_result, "ticket_id", None) or state.get("ticket_id")
        })
        
        self.logger.info("🧭 NODE_INTENT RESULT: intent=%s action=%s ticket=%s", 
                        intent_result.intent, 
                        getattr(intent_result, "action", None),
                        getattr(intent_result, "ticket_id", None))
        
        return state

    def node_review_dispatcher(self, state: ConversationState) -> ConversationState:
        return ReviewBranchMixin.node_review_dispatcher(self, state)  # type: ignore[arg-type]

    def node_ticket_creation_loop(self, state: ConversationState) -> ConversationState:
        return TicketCreationBranchMixin.node_ticket_creation_loop(self, state)  # type: ignore[arg-type]

    def _validate_comment(self, comment: str) -> CommentValidationOutput:
        # Heuristic word-count gate applies to both paths
        if len((comment or "").split()) < 15:
            msg = "Too short (<15 words). Please include what changed, why, and steps."
            self.logger.info("validate_comment: word-count gate -> invalid")
            return CommentValidationOutput(valid=False, reasons=[msg])

        if not self.has_llm:
            # Keep heuristic behavior unchanged
            ok = any(k in comment.lower() for k in ["what", "why", "step"])
            reasons: List[str] = [] if ok else ["Missing what/why/step."]
            out = CommentValidationOutput(valid=ok, reasons=reasons)
            self.logger.info("validate_comment[fallback]: valid=%s", ok)
            return out

        # LLM: detect presence of what/why/steps and placeholders; do not judge length
        check_prompt = ChatPromptTemplate.from_messages([
            (
                "system",
                """
                Analyze this review comment and output only JSON with fields:
                  present_what: boolean (does it clearly state what changed?)
                  present_why: boolean (does it clearly state why it changed?)
                  present_steps: boolean (at least one actionable step described?)
                  placeholders: string[] (list any placeholder tokens found like 'TBD','N/A','placeholder','to be decided','fix later','lorem')
                  reasons: string[] (brief notes on any missing element)
                Only JSON.
                """.strip(),
            ),
            ("user", "{input}")
        ])
        chain = check_prompt | self._llm().with_structured_output(LLMCommentCheck)  # type: ignore
        llm_check: LLMCommentCheck = chain.invoke({"input": comment})  # type: ignore
        try:
            self.logger.info(
                "validate_comment[llm]: what=%s why=%s steps=%s placeholders=%d",
                getattr(llm_check, 'present_what', None), getattr(llm_check, 'present_why', None), getattr(llm_check, 'present_steps', None), len(getattr(llm_check, 'placeholders', []) or []),
            )
        except Exception:
            self.logger.debug("validate_comment[llm]: raw=%r", llm_check)

        reasons: List[str] = []
        reasons.extend(getattr(llm_check, 'reasons', []) or [])
        if not llm_check.present_what:
            reasons.append("Missing clear 'what changed'.")
        if not llm_check.present_why:
            reasons.append("Missing clear 'why'.")
        if not llm_check.present_steps:
            reasons.append("Missing actionable steps.")
        if getattr(llm_check, 'placeholders', []):
            reasons.append("Contains placeholders: " + ", ".join(llm_check.placeholders))

        valid = llm_check.present_what and llm_check.present_why and llm_check.present_steps and not llm_check.placeholders
        return CommentValidationOutput(valid=bool(valid), reasons=reasons)

    def _extract_summary_steps_llm(self, comment: str) -> Optional[LLMExtractSummarySteps]:
        """Use LLM to extract a succinct summary and explicit resolution steps from a valid comment.
        Returns None if LLM not available or on failure.
        """
        if not self.has_llm:
            return None
        try:
            prompt = ChatPromptTemplate.from_messages([
                (
                    "system",
                    """
                    Extract a concise summary (max 200 chars) and resolution_steps (bulleted or numbered string)
                    from the following engineer comment. Output only JSON with keys: summary, resolution_steps.
                    """.strip(),
                ),
                ("user", "{input}")
            ])
            chain = prompt | self._llm().with_structured_output(LLMExtractSummarySteps)  # type: ignore
            out: LLMExtractSummarySteps = chain.invoke({"input": comment})  # type: ignore
            return out
        except Exception:
            self.logger.exception("LLM extract summary/steps failed")
            return None

    def node_review_action_dispatcher(self, state: ConversationState) -> ConversationState:
        # Delegate to mixin implementation to keep behavior centralized (incl. comment flow routing)
        return ReviewBranchMixin.node_review_action_dispatcher(self, state)  # type: ignore[arg-type]
        

    def node_approve_loop(self, state: ConversationState) -> ConversationState:
        return ReviewBranchMixin.node_approve_loop(self, state)  # type: ignore[arg-type]

    def node_reject_loop(self, state: ConversationState) -> ConversationState:
        return ReviewBranchMixin.node_reject_loop(self, state)  # type: ignore[arg-type]

    def node_edit_loop(self, state: ConversationState) -> ConversationState:
        return ReviewBranchMixin.node_edit_loop(self, state)  # type: ignore[arg-type]

    def node_ticket_slot_filler(self, state: ConversationState) -> ConversationState:
        return TicketCreationBranchMixin.node_ticket_slot_filler(self, state)  # type: ignore[arg-type]

    def _create_ticket_from_context(self, state: ConversationState) -> ConversationState:
        # Delegate to mixin implementation to keep logic modularized
        return TicketCreationBranchMixin._create_ticket_from_context(self, state)  # type: ignore[arg-type]

    

    def node_collect_or_validate_comment(self, state: ConversationState) -> ConversationState:
        # Treat incoming message as comment if we're expecting it
        comment = state.get("message", "")
        self.logger.debug("node_collect_comment: enter ticket=%s action=%s", state.get("ticket_id"), state.get("action"))
        out = self._validate_comment(comment)
        if not out.valid:
            state.update({
                "response": "Comments must be at least 15 words and include what changed, why, and steps.",
                "type": "comment_invalid",
                "next_expected": "awaiting_review_comment",
            })
            self.logger.info("node_collect_comment: invalid comment")
            return state
        # persist
        ticket_id = state.get("ticket_id") or ""
        action = state.get("action") or "approve"
        # If LLM is available, extract summary and steps; otherwise keep heuristic behavior
        extracted = self._extract_summary_steps_llm(comment)
        summary = (extracted.summary if extracted and extracted.summary else comment[:200])
        if len(summary) > 200:
            summary = summary[:200] + "..."
        steps = (extracted.resolution_steps if extracted and extracted.resolution_steps else comment)
        rc = ReviewComment(
            summary=summary,
            resolution_steps=steps,
            ticket_id=ticket_id,
            user=state.get("user") or "anonymous",
            timestamp=datetime.now().isoformat(),
            action=action,
        )
        self._append_memory(rc)
        tickets = self.processor.load_tickets()
        for t in tickets:
            if t.ticket_no == ticket_id:
                if action == "approve":
                    t.status = "approved"
                elif action == "reject":
                    t.status = "rejected"
                elif action == "edit":
                    # After edits, ticket returns to open for reprocessing
                    t.status = "open"
                t.updated_at = datetime.now().isoformat()
                # Persist review metadata
                t.last_review_summary = rc.summary
                t.last_resolution_steps = rc.resolution_steps
                t.last_review_action = rc.action
                t.last_reviewed_by = rc.user
                t.last_reviewed_at = rc.timestamp
                break
        self.processor.save_tickets(tickets)
        # Build confirmation text with a short recap of next steps
        steps_preview = steps.strip().splitlines()
        if len(steps_preview) > 3:
            steps_preview = steps_preview[:3]
        next_steps_text = " ".join(steps_preview)
        if len(next_steps_text) > 240:
            next_steps_text = next_steps_text[:240] + "..."
        confirmation = (
            f"Your comments are valid. Ticket {ticket_id} marked as {action.upper()}. "
            f"Summary and steps have been recorded. Next steps: {next_steps_text}"
        )
        state.update({
            "response": confirmation,
            "type": "comment_processed",
            "next_expected": None,
            "tickets": [t.to_dict()] if t else None,
        })
        self.logger.info("node_collect_comment: %s -> %s", ticket_id, action)
        return state

    def node_answer_qa(self, state: ConversationState) -> ConversationState:
        return QABranchMixin.node_answer_qa(self, state)  # type: ignore[arg-type]

    def node_help(self, state: ConversationState) -> ConversationState:
        state.update({
            "response": (
            "🤖 How can I assist you today?\n"
            "Here are some things you can ask me to do:\n"
            "• 🆕 Create a new ticket: Just describe the issue (e.g., 'New ticket: Unable to login').\n"
            "• 📋 View tickets: Ask to 'Show open tickets' or filter by status/severity.\n"
            "• 🔍 Review a ticket: Mention the ticket ID (e.g., 'Review TICKET-1234').\n"
            "• ✅ Approve/Reject/Edit a ticket: Specify the action and ticket ID (e.g., 'Approve TICKET-1234').\n\n"
            "💡 Need help? Just type your question!"
            ),
            "type": "help",
        })
        return state

    def _build_graph(self):  # pragma: no cover (wiring)
        g = StateGraph(ConversationState)

        # Main workflow nodes
        g.add_node("intent_router", self.node_intent)
        g.add_node("slot_filler", self.node_ticket_slot_filler)
        g.add_node("answer_qa", self.node_answer_qa)
        g.add_node("help", self.node_help)

        # Enhanced review workflow nodes
        g.add_node("review_dispatcher", self.node_review_dispatcher)
        g.add_node("approve_loop", self.node_approve_loop)
        g.add_node("reject_loop", self.node_reject_loop)
        g.add_node("edit_loop", self.node_edit_loop)
        # New: direct comment validation as a graph node (previously only via short-circuit)
        g.add_node("comment_validation", self.node_collect_or_validate_comment)

        g.set_entry_point("intent_router")

        def route_after_intent(state: ConversationState):
            intent = state.get("intent")
            self.logger.info("🔀 ROUTE_AFTER_INTENT: intent=%s", intent)
            if intent == "create_ticket":
                self.logger.info("🔀 ROUTE_AFTER_INTENT → create_ticket (slot_filler)")
                return "slot_filler"
            if intent == "review_action":
                self.logger.info("🔀 ROUTE_AFTER_INTENT → review_dispatcher")
                return "review_dispatcher"
            if intent == "qa":
                self.logger.info("🔀 ROUTE_AFTER_INTENT → answer_qa")
                return "answer_qa"
            self.logger.info("🔀 ROUTE_AFTER_INTENT → help")
            return "help"

        g.add_conditional_edges("intent_router", route_after_intent)

        # Review dispatcher routing
        def route_after_dispatcher(state: ConversationState):
            # Route based on dispatcher hint; fall back to END when handled inline
            route = state.get("route_to")
            if route in ("comment_validation", "approve_loop", "reject_loop", "edit_loop"):
                return route  # type: ignore[return-value]
            return END

        g.add_conditional_edges("review_dispatcher", route_after_dispatcher)

        # Terminal edges for review sub-nodes
        g.add_edge("comment_validation", END)
        g.add_edge("approve_loop", END)
        g.add_edge("reject_loop", END)
        g.add_edge("edit_loop", END)

        # All other nodes end after processing
        g.add_edge("slot_filler", END)
        g.add_edge("answer_qa", END)
        g.add_edge("help", END)

        # Compile with in-memory checkpointer when available
        try:
            if getattr(self, "checkpointer", None) is not None:
                compiled = g.compile(checkpointer=self.checkpointer)
            else:
                compiled = g.compile()
        except Exception:
            compiled = g.compile()
        self.logger.info("graph compiled with enhanced review workflow")
        return compiled

    def run(self, message: str, user: str = "anonymous", ticket_id: Optional[str] = None, action: Optional[str] = None, 
            conversation_context: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        self.logger.info("🚀 RUN START: user=%s ticket=%s action=%s context=%s", user, ticket_id, action, bool(conversation_context))
        self.logger.info("🚀 RUN MESSAGE: %s", message[:200])

        state: ConversationState = {
            "message": message,
            "user": user,
            "ticket_id": ticket_id,
            "action": action,  # type: ignore
            "slots": {},
            "ticket_context": {},
            "conversation_turn": 0,
            "collected_info": [],
            "review_action_type": None,
            "review_context": {},
            "original_ticket_data": None
        }
        self.logger.info("🚀 INITIAL STATE: %s", {k: v for k, v in state.items() if k not in ['original_ticket_data']})

        # Determine a thread_id for checkpointer continuity
        thread_id: Optional[str] = None
        if conversation_context and conversation_context.get("thread_id"):
            thread_id = conversation_context.get("thread_id")  # type: ignore
        if not thread_id:
            if conversation_context and conversation_context.get("review_action_type") and (conversation_context.get("ticket_id") or ticket_id):
                thread_id = f"review:{user}:{conversation_context.get('ticket_id') or ticket_id}:{conversation_context.get('review_action_type')}"
            elif conversation_context and conversation_context.get("next_expected") == "awaiting_ticket_details":
                thread_id = f"create:{user}"
            else:
                norm_ticket_for_thread = ticket_id or self._normalize_ticket_id_in_text(message or "")
                if norm_ticket_for_thread and action in ("approve", "reject", "edit"):
                    thread_id = f"review:{user}:{norm_ticket_for_thread}:{action}"
                else:
                    thread_id = f"chat:{user}"
        # Note: no server-side sessions; rely on thread_id and client-provided conversation_context

        # Continue ticket creation conversation
        if (conversation_context and conversation_context.get("next_expected") == "awaiting_ticket_details" and self.graph is not None):
            self.logger.info("🔄 CONTINUING TICKET CREATION conversation")
            state.update({
                "ticket_context": conversation_context.get("ticket_context", {}),
                "conversation_turn": conversation_context.get("conversation_turn", 0),
                "collected_info": conversation_context.get("collected_info", []),
                "next_expected": conversation_context.get("next_expected")
            })
            self.logger.info(
                "🔄 RESTORED CREATE STATE: turn=%s next=%s old_context=%s",
                state.get("conversation_turn"),
                state.get("next_expected"),
                state.get("ticket_context"),
            )
            result = self.node_ticket_creation_loop(state)
            out = {
                "response": result.get("response", ""),
                "type": result.get("type", "help"),
                "ticket_id": result.get("ticket_id"),
                "action": result.get("action"),
                "tickets": result.get("tickets"),
                "conversation_context": {
                    "thread_id": thread_id,
                    "ticket_context": result.get("ticket_context", {}),
                    "conversation_turn": result.get("conversation_turn", 0),
                    "collected_info": result.get("collected_info", []),
                    "next_expected": result.get("next_expected")
                } if result.get("type") == "clarification_needed" else None
            }
            return out

        # Continue review workflow conversation
        if (conversation_context and conversation_context.get("next_expected") and conversation_context.get("next_expected").startswith("awaiting_") and conversation_context.get("review_action_type") and self.graph is not None):
            self.logger.info("🔄 CONTINUING REVIEW WORKFLOW conversation")
            self.logger.info("🔄 REVIEW CONTEXT: %s", conversation_context)
            state.update({
                "ticket_id": conversation_context.get("ticket_id") or ticket_id,
                "review_action_type": conversation_context.get("review_action_type"),
                "review_context": conversation_context.get("review_context", {}),
                "original_ticket_data": conversation_context.get("original_ticket_data"),
                "conversation_turn": conversation_context.get("conversation_turn", 0),
                "next_expected": conversation_context.get("next_expected")
            })
            self.logger.info("🔄 RESTORED STATE: %s", {k: v for k, v in state.items() if k not in ['original_ticket_data']})
            action_type = state.get("review_action_type")
            self.logger.info("🔄 ROUTING TO: %s loop", action_type)
            if action_type == "approve":
                result = self.node_approve_loop(state)
            elif action_type == "reject":
                result = self.node_reject_loop(state)
            elif action_type == "edit":
                result = self.node_edit_loop(state)
            else:
                result = {"response": "Unknown review action type", "type": "error"}
            self.logger.info("🔄 LOOP RESULT: type=%s next_expected=%s", result.get("type"), result.get("next_expected"))
            out = {
                "response": result.get("response", ""),
                "type": result.get("type", "help"),
                "ticket_id": result.get("ticket_id"),
                "action": result.get("action"),
                "tickets": result.get("tickets"),
                "conversation_context": {
                    "thread_id": thread_id,
                    "ticket_id": result.get("ticket_id"),
                    "review_action_type": result.get("review_action_type"),
                    "review_context": result.get("review_context", {}),
                    "original_ticket_data": result.get("original_ticket_data"),
                    "conversation_turn": result.get("conversation_turn", 0),
                    "next_expected": result.get("next_expected")
                } if result.get("next_expected") and result.get("next_expected") not in ["completed", "cancelled"] else None
            }
            self.logger.info("🔄 FINAL OUTPUT: type=%s has_context=%s", out.get("type"), bool(out.get("conversation_context")))
            return out

        if self.graph is None:
            from app.services.chat_service import ChatService
            svc = ChatService()
            ml = (message or "").lower().strip()
            self.logger.info("🚨 GRAPH UNAVAILABLE: using legacy routing")
            if svc.is_ticket_creation(ml):
                return svc.handle_ticket_creation(message, user)
            if svc.is_status_query(ml):
                return svc.handle_status_query(ml)
            if svc.is_review_action(ml):
                return svc.handle_review_action(message, user)
            return svc.handle_general_query(message)

        self.logger.info("📊 INVOKING GRAPH with state: %s", {k: v for k, v in state.items() if k not in ['original_ticket_data']})
        try:
            result = self.graph.invoke(state, config={"configurable": {"thread_id": thread_id}})
        except TypeError:
            result = self.graph.invoke(state)
        self.logger.info("📊 GRAPH RESULT: type=%s ticket=%s next_expected=%s", result.get("type"), result.get("ticket_id"), result.get("next_expected"))

        out = {
            "response": result.get("response", ""),
            "type": result.get("type", "help"),
            "ticket_id": result.get("ticket_id"),
            "action": result.get("action"),
            "tickets": result.get("tickets"),
            "conversation_context": None
        }

        if result.get("type") == "clarification_needed" and result.get("next_expected") == "awaiting_ticket_details":
            out["conversation_context"] = {
                "thread_id": thread_id,
                "ticket_context": result.get("ticket_context", {}),
                "conversation_turn": result.get("conversation_turn", 0),
                "collected_info": result.get("collected_info", []),
                "next_expected": result.get("next_expected")
            }
        elif (result.get("next_expected") and result.get("next_expected").startswith("awaiting_") and result.get("review_action_type")):
            out["conversation_context"] = {
                "thread_id": thread_id,
                "ticket_id": result.get("ticket_id"),
                "review_action_type": result.get("review_action_type"),
                "review_context": result.get("review_context", {}),
                "original_ticket_data": result.get("original_ticket_data"),
                "conversation_turn": result.get("conversation_turn", 0),
                "next_expected": result.get("next_expected")
            }

        self.logger.info("🎯 FINAL RESULT: type=%s has_context=%s", out.get("type"), bool(out.get("conversation_context")))
        return out


def get_agent() -> AgenticChat:
    # Singleton-ish initializer
    global _AGENT_SINGLETON
    try:
        return _AGENT_SINGLETON
    except NameError:
        _AGENT_SINGLETON = AgenticChat()
        return _AGENT_SINGLETON
