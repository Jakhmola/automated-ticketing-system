from __future__ import annotations
from typing import Optional
import logging

try:
    from langchain_core.prompts import ChatPromptTemplate
except Exception:  # pragma: no cover
    ChatPromptTemplate = None  # type: ignore

class IntentRouterMixin:
    logger: logging.Logger
    has_llm: bool

    def _intent_router(self, state):  # returns IntentRouterOutput from host
        text = (state.get("message") or "").lower()

        # Prefer explicit API-provided action/ticket_id over text parsing
        explicit_action = (state.get("action") or "").lower() if state.get("action") else None
        explicit_ticket = state.get("ticket_id")
        if explicit_action in {"approve", "reject", "edit"} or explicit_ticket:
            out = self.IntentRouterOutput(  # type: ignore[attr-defined]
                intent="review_action",
                action=explicit_action if explicit_action in {"approve", "reject", "edit"} else None,  # type: ignore
                ticket_id=explicit_ticket,
            )
            self.logger.info("intent_router[explicit]: action=%s ticket=%s -> %s", explicit_action, explicit_ticket, out.intent)
            return out

        if not self.has_llm:
            if any(k in text for k in ["new ticket", "create ticket", "report"]):
                out = self.IntentRouterOutput(intent="create_ticket")  # type: ignore[attr-defined]
                self.logger.info("intent_router[fallback]: %s -> %s", text[:80], out.intent)
                return out
            if any(k in text for k in ["approve", "reject", "edit", "review"]):
                action = None
                for a in ["approve", "reject", "edit"]:
                    if a in text:
                        action = a  # type: ignore
                        break
                ticket_id = None
                for w in text.split():
                    if w.startswith("ticket-") or w.startswith("#"):
                        ticket_id = w.replace("#", "").upper()
                        break
                out = self.IntentRouterOutput(intent="review_action", action=action, ticket_id=ticket_id)  # type: ignore[attr-defined]
                self.logger.info("intent_router[fallback]: action=%s ticket=%s", action, ticket_id)
                return out
            if any(k in text for k in ["show", "list", "status", "tickets", "open", "closed", "severity", "needs-review", "propose", "fix", "what"]):
                out = self.IntentRouterOutput(intent="qa")  # type: ignore[attr-defined]
                self.logger.info("intent_router[fallback]: %s -> %s", text[:80], out.intent)
                return out
            out = self.IntentRouterOutput(intent="unknown")  # type: ignore[attr-defined]
            self.logger.info("intent_router[fallback]: %s -> %s", text[:80], out.intent)
            return out

        # LLM-based routing when available
        prompt = ChatPromptTemplate.from_messages([
            (
                "system",
                (
                    """
                    You are an intent router for an IT ticketing chat.
                    Output only strict JSON with fields:
                      - intent: one of [qa, create_ticket, review_action, unknown]
                      - ticket_id: optional; if text mentions a ticket like 'ticket 5', '#5', or 'TICKET-5',
                                    normalize to 'TICKET-0005' (4 digits).
                      - action: optional; if user requests approve/reject/edit, set accordingly.

                    Intent rules:
                    - qa: Questions about tickets, status queries, propose fixes, show/list tickets, get info
                    - create_ticket: Creating new tickets ("new ticket", "create ticket", "report issue") 
                      OR providing additional information that sounds like ticket details (symptoms, error messages, system names, severity indicators)
                    - review_action: If the user explicitly says approve/reject/edit with a ticket id, set that action.
                      If the user says only 'review <ticket>' or 'review ticket no. <n>' without an explicit action, set intent=review_action,
                      include ticket_id, and leave action null/omitted. Do NOT infer 'edit' (or any action) from 'review' alone.
                    - unknown: Unclear requests, greetings, unrelated chatter

                    IMPORTANT: If the message contains technical details, system names, error descriptions, 
                    severity indicators (urgent, critical, down, broken, not working), or problem descriptions
                    WITHOUT explicit ticket creation keywords, classify as "create_ticket".

                    No prose, only JSON.
                    """
                ).strip(),
            ),
            ("user", "{input}")
        ])
        chain = prompt | self._llm().with_structured_output(self.IntentRouterOutput)  # type: ignore[attr-defined]
        out = chain.invoke({"input": state.get("message", "")})  # type: ignore
        try:
            self.logger.info("intent_router[llm]: intent=%s ticket=%s action=%s", getattr(out, 'intent', None), getattr(out, 'ticket_id', None), getattr(out, 'action', None))
        except Exception:
            self.logger.debug("intent_router[llm]: raw=%r", out)
        return out
