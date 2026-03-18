from __future__ import annotations
from typing import Any, Dict, List, Optional
import logging

try:
    from langchain_core.prompts import ChatPromptTemplate
except Exception:  # pragma: no cover
    ChatPromptTemplate = None  # type: ignore

# This module expects to be mixed into AgenticChat (uses self._llm, self._lookup_ticket, etc.)
class QABranchMixin:
    logger: logging.Logger

    # The following helper methods must be provided by the host class:
    # _list_all, _list_by_status, _list_by_severity,
    # _lookup_ticket, _normalize_ticket_id_in_text, _llm, has_llm

    def _qa_list_by_status(self, status: str) -> List[Dict[str, Any]]:  # type: ignore[override]
        tickets = self._list_by_status(status)
        self.logger.info("_qa_list_by_status: status=%s count=%d", status, len(tickets))
        return [t.to_dict() for t in tickets]

    def _qa_list_by_severity(self, severity: str) -> List[Dict[str, Any]]:  # type: ignore[override]
        tickets = self._list_by_severity(severity)
        self.logger.info("_qa_list_by_severity: severity=%s count=%d", severity, len(tickets))
        return [t.to_dict() for t in tickets]

    def _qa_list_combined(self, status: Optional[str] = None, severity: Optional[str] = None) -> List[Dict[str, Any]]:  # type: ignore[override]
        all_tickets = self._list_all()
        filtered: List[Any] = []
        for t in all_tickets:
            if status and t.status != status:
                continue
            if severity and t.severity != severity:
                continue
            filtered.append(t)
        self.logger.info("_qa_list_combined: status=%s severity=%s count=%d", status, severity, len(filtered))
        return [t.to_dict() for t in filtered]

    def _qa_lookup_ticket(self, ticket_id: str) -> Optional[Dict[str, Any]]:  # type: ignore[override]
        t = self._lookup_ticket(ticket_id)
        if t:
            self.logger.info("_qa_lookup_ticket: found ticket=%s", ticket_id)
            return t.to_dict()
        self.logger.info("_qa_lookup_ticket: ticket not found=%s", ticket_id)
        return None

    def _qa_list_all(self) -> List[Dict[str, Any]]:
        """Get all tickets (limit to 15 to keep responses concise)."""
        tickets = self._list_all()
        self.logger.info("_qa_list_all: count=%d", len(tickets))
        return [t.to_dict() for t in tickets[:15]]

    def _qa_propose_fix(self, ticket_id: str, ticket_obj: Optional[Any] = None) -> Optional[str]:
        """Generate or retrieve proposed fix for a ticket.
        Accepts an optional ticket object to avoid duplicate lookups when already available.
        """
        t = ticket_obj or self._lookup_ticket(ticket_id)
        if not t:
            self.logger.info("_qa_propose_fix: ticket not found=%s", ticket_id)
            return None
        if getattr(t, "proposed_fix", None):
            self.logger.info("_qa_propose_fix: existing fix for %s", ticket_id)
            return t.proposed_fix  # type: ignore[attr-defined]
        try:
            fix = self.processor.generate_proposed_fix(t)  # type: ignore[attr-defined]
            tickets = self.processor.load_tickets()  # type: ignore[attr-defined]
            from app.services.utils.ticket_utils import set_proposed_fix_and_save
            set_proposed_fix_and_save(self.processor, tickets, t, fix)  # type: ignore[arg-type]
            self.logger.info("_qa_propose_fix: generated and saved fix for %s", ticket_id)
            return fix
        except Exception as e:  # pragma: no cover
            self.logger.warning("_qa_propose_fix: failed to generate fix for %s: %s", ticket_id, e)
            return None

    def _qa_next_steps(self, ticket_id: str) -> Optional[str]:
        """Generate next steps for a single ticket. LLM-backed with safe fallback."""
        t = self._lookup_ticket(ticket_id)
        if not t:
            self.logger.info("_qa_next_steps: ticket not found=%s", ticket_id)
            return None
        if not getattr(self, "has_llm", False):
            base = [
                f"Next steps for {ticket_id}:",
                "- Validate recent changes or logs related to the issue",
                "- Reproduce the problem and capture timestamps",
                "- Collect relevant logs/metrics and attach to the ticket",
                "- If impact is high, notify the on-call or escalate per SOP",
            ]
            return "\n".join(base)
        try:
            prompt = ChatPromptTemplate.from_messages([
                (
                    "system",
                    (
                        "You are an SRE assistant. Given a ticket, return 3-6 concise, safe, actionable next steps. "
                        "Use short bullets, no destructive commands. If information is missing, suggest what to collect."
                    ),
                ),
                (
                    "user",
                    (
                        "Ticket:\n"
                        f"ID: {t.ticket_no}\n"
                        f"Description: {t.description}\n"
                        f"Issue Type: {t.issue_type}\n"
                        f"Severity: {t.severity}\n"
                        f"System: {t.affected_system}\n"
                    ),
                ),
            ])
            chain = prompt | self._llm()  # type: ignore
            out = chain.invoke({})  # type: ignore
            text = getattr(out, "content", None) or getattr(out, "text", None) or str(out)
            return (text or "No next steps generated.").strip()
        except Exception:  # pragma: no cover
            self.logger.exception("_qa_next_steps LLM failed, using fallback")
            base = [
                f"Next steps for {ticket_id}:",
                "- Validate recent changes or logs related to the issue",
                "- Reproduce the problem and capture timestamps",
                "- Collect relevant logs/metrics and attach to the ticket",
                "- If impact is high, notify the on-call or escalate per SOP",
            ]
            return "\n".join(base)

    # LLM selection/response (moved here to keep QA cohesive)
    def _llm_qa_tool_selection(self, message: str):
        from .qa_types import QAToolCall  # local import to avoid cycles
        if not getattr(self, "has_llm", False):
            tools = []
            params: Dict[str, Any] = {}
            reasoning = "Fallback: no LLM available"
            normalized = self._normalize_ticket_id_in_text(message)
            if normalized:
                tools.append("lookup_ticket")
                params["ticket_id"] = normalized
            elif "high" in message.lower() and "severity" in message.lower():
                tools.append("list_by_severity")
                params["severity"] = "High"
            elif "open" in message.lower():
                tools.append("list_by_status")
                params["status"] = "open"
            elif "needs-review" in message.lower() or "review" in message.lower():
                tools.append("list_by_status")
                params["status"] = "needs-review"
            else:
                tools.append("list_all")
            return QAToolCall(tools_needed=tools, parameters=params, reasoning=reasoning)

        from .qa_types import QAToolCall as _QAToolCall
        prompt = ChatPromptTemplate.from_messages([
            (
                "system",
                """
                You are a tool selection agent for an IT ticketing system Question-Answering.
                
                Available tools:
                - list_by_status: Get tickets by status (open, closed, needs-review, approved, rejected)
                - list_by_severity: Get tickets by severity (Low, Medium, High, Critical)
                - list_combined: Get tickets by both status AND severity
                - lookup_ticket: Get specific ticket by ID
                - list_all: Get all tickets
                - propose_fix: Generate/get proposed fix for a specific ticket
                - next_steps: Get next steps or detailed guidance for a ticket
                - general_answer: For general questions not about specific tickets
                
                Analyze the user query and output JSON with:
                - tools_needed: array of tool names to call
                - parameters: object with tool parameters (use ticket_id, status, severity as keys)
                - reasoning: brief explanation of tool selection
                
                Examples:
                - "show open high severity" → tools_needed: ["list_combined"], parameters: {{"status": "open", "severity": "High"}}
                - "ticket 5 status" → tools_needed: ["lookup_ticket"], parameters: {{"ticket_id": "5"}}
                - "propose fix for ticket 3" → tools_needed: ["lookup_ticket", "propose_fix"], parameters: {{"ticket_id": "3"}}
                - "what are the next steps for ticket 2" → tools_needed: ["lookup_ticket", "next_steps"], parameters: {{"ticket_id": "2"}}
                - "Give me proposed fix for ticket no. 50" → tools_needed: ["lookup_ticket", "propose_fix"], parameters: {{"ticket_id": "50"}}
                - "show ticket number 25" → tools_needed: ["lookup_ticket"], parameters: {{"ticket_id": "25"}}
                - "status of TICKET-0010" → tools_needed: ["lookup_ticket"], parameters: {{"ticket_id": "TICKET-0010"}}
                
                Important: Extract ticket numbers from any format like "ticket no. X", "ticket number X", "ticket X", "#X", "TICKET-XXXX".
                
                Only JSON output.
                """.strip(),
            ),
            ("user", "{input}")
        ])
        try:
            chain = prompt | self._llm().with_structured_output(_QAToolCall)  # type: ignore
            out = chain.invoke({"input": message})  # type: ignore
            self.logger.info(
                "_llm_qa_tool_selection: tools=%s reasoning=%s",
                getattr(out, "tools_needed", []), getattr(out, "reasoning", ""),
            )
            return out
        except Exception as e:  # pragma: no cover
            self.logger.warning("_llm_qa_tool_selection failed: %s, using fallback", e)
            return _QAToolCall(tools_needed=["general_answer"], parameters={}, reasoning="LLM tool selection failed")

    def _llm_qa_response_generation(self, message: str, tool_results: Dict[str, Any]) -> str:
        # Simple, no extra context building; return plain string
        if not getattr(self, "has_llm", False):
            tickets = tool_results.get("tickets", [])
            if tool_results.get("proposed_fix"):
                return f"Proposed fix: {tool_results['proposed_fix']}"
            if tool_results.get("next_steps"):
                return str(tool_results["next_steps"])
            if tickets:
                return f"Found {len(tickets)} ticket{'s' if len(tickets) != 1 else ''}."
            if tool_results.get("error"):
                return str(tool_results["error"])
            return "How can I help with tickets? Ask about a ticket, status, or severity."

        prompt = ChatPromptTemplate.from_messages([
            (
                "system",
                "Be concise and helpful for an IT ticketing system query. Return only the response text.",
            ),
            ("user", "{query}")
        ])
        try:
            out = (prompt | self._llm())( {"query": message} )  # type: ignore
            return getattr(out, "content", None) or getattr(out, "text", None) or str(out)
        except Exception:
            return "I couldn't process that. Try asking about a ticket or list by status."

    def node_answer_qa(self, state: Dict[str, Any]) -> Dict[str, Any]:  # ConversationState-compatible
        message = state.get("message", "")
        self.logger.debug("node_answer_qa: enter with message=%s", message[:100])

        tool_call = self._llm_qa_tool_selection(message)
        self.logger.info("node_answer_qa: selected tools=%s parameters=%s", tool_call.tools_needed, tool_call.parameters)

        tickets_data: List[Dict[str, Any]] = []
        tool_results: Dict[str, Any] = {}

        tools = tool_call.tools_needed or []

        # Special supported 2-step flows: lookup -> (propose_fix|next_steps)
        if (
            len(tools) == 2 and
            tools[0] == "lookup_ticket" and tools[1] in ("propose_fix", "next_steps")
        ):
            tid_raw = tool_call.parameters.get("ticket_id")
            if not tid_raw:
                tool_results["error"] = "Please specify a ticket id (e.g., TICKET-0005)."
            else:
                final_tid = self._normalize_ticket_id_in_text(str(tid_raw)) or str(tid_raw)
                # Lookup once and reuse object to avoid duplicate lookups
                t_obj = self._lookup_ticket(final_tid)
                if not t_obj:
                    tool_results["error"] = f"Ticket {final_tid} not found"
                else:
                    tickets_data = [t_obj.to_dict()]
                    if tools[1] == "propose_fix":
                        fix = self._qa_propose_fix(final_tid, t_obj)
                        if fix:
                            tool_results["proposed_fix"] = fix
                        else:
                            tool_results["error"] = f"Could not generate fix for ticket {final_tid}"
                    else:  # next_steps
                        steps = self._qa_next_steps(final_tid)
                        if steps:
                            tool_results["next_steps"] = steps
                        else:
                            tool_results["error"] = f"Could not generate next steps for ticket {final_tid}"

        # Single-tool flows
        elif len(tools) == 1:
            tool = tools[0]
            if tool == "lookup_ticket":
                tid_raw = tool_call.parameters.get("ticket_id")
                final_tid = self._normalize_ticket_id_in_text(str(tid_raw)) if tid_raw else None
                final_tid = final_tid or (str(tid_raw) if tid_raw else None)
                if not final_tid:
                    tool_results["error"] = "Please provide a ticket id to look up."
                else:
                    ticket = self._qa_lookup_ticket(final_tid)
                    if ticket:
                        tickets_data = [ticket]
                    else:
                        tool_results["error"] = f"Ticket {final_tid} not found"

            elif tool == "list_by_status":
                status = tool_call.parameters.get("status", "open")
                tickets_data = self._qa_list_by_status(status)

            elif tool == "list_by_severity":
                severity = tool_call.parameters.get("severity", "High")
                tickets_data = self._qa_list_by_severity(severity)

            elif tool == "list_combined":
                status = tool_call.parameters.get("status")
                severity = tool_call.parameters.get("severity")
                tickets_data = self._qa_list_combined(status, severity)

            elif tool == "list_all":
                tickets_data = self._qa_list_all()

            elif tool == "propose_fix":
                tid_raw = tool_call.parameters.get("ticket_id")
                if not tid_raw:
                    tool_results["error"] = "Please specify a ticket id for proposed fix."
                else:
                    final_tid = self._normalize_ticket_id_in_text(str(tid_raw)) or str(tid_raw)
                    # Lookup once to both validate existence and avoid duplicate lookup inside proposer
                    t_obj = self._lookup_ticket(final_tid)
                    if not t_obj:
                        tool_results["error"] = f"Ticket {final_tid} not found"
                    else:
                        fix = self._qa_propose_fix(final_tid, t_obj)
                        if fix:
                            tool_results["proposed_fix"] = fix
                            tickets_data = [t_obj.to_dict()]
                        else:
                            tool_results["error"] = f"Could not generate fix for ticket {final_tid}"

            elif tool == "next_steps":
                tid_raw = tool_call.parameters.get("ticket_id")
                if not tid_raw:
                    tool_results["error"] = "Please specify a ticket id for next steps."
                else:
                    final_tid = self._normalize_ticket_id_in_text(str(tid_raw)) or str(tid_raw)
                    steps = self._qa_next_steps(final_tid)
                    if steps:
                        tool_results["next_steps"] = steps
                        ticket = self._qa_lookup_ticket(final_tid)
                        if ticket:
                            tickets_data = [ticket]
                    else:
                        tool_results["error"] = f"Could not generate next steps for ticket {final_tid}"

            elif tool == "general_answer":
                tool_results["general_query"] = True

        # Multiple tools (not supported) → leave them and generate a general response
        else:
            tool_results["general_query"] = True

        # Decide response text/type
        response_text = ""
        response_type = "general_qa"

        if tool_results.get("error"):
            response_text = str(tool_results["error"])
            response_type = "error"
        elif tool_results.get("proposed_fix"):
            response_text = tool_results["proposed_fix"]
            response_type = "proposed_fix"
        elif tool_results.get("next_steps"):
            response_text = str(tool_results["next_steps"])
            response_type = "next_steps"
        elif len(tickets_data) == 1:
            t = tickets_data[0]
            response_text = (
                f"🎫 Ticket {t.get('ticket_no')}\n"
                f"📋 Status: {t.get('status')}\n"
                f"⚠️ Severity: {t.get('severity', 'n/a')}\n"
                f"🖥️ System: {t.get('affected_system', 'n/a')}"
            )
            response_type = "ticket_detail"
        elif tickets_data:
            count = len(tickets_data)
            response_text = (
                f"Found {count} tickets (showing first 5):" if count > 5 else f"Found {count} ticket{'s' if count != 1 else ''}:"
            )
            response_type = "ticket_list"
        else:
            # General response via LLM (or simple fallback)
            response_text = self._llm_qa_response_generation(message, tool_results)
            response_type = "general_qa"

        state.update({
            "response": response_text,
            "type": response_type,
            "tickets": tickets_data if tickets_data else None,
        })
        return state
