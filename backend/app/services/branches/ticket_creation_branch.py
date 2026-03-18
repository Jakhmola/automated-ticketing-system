from __future__ import annotations
from typing import Any, Dict, List
from datetime import datetime
import logging

try:
    from langchain_core.prompts import ChatPromptTemplate  # type: ignore
except Exception:  # pragma: no cover
    ChatPromptTemplate = None  # type: ignore

try:
    from .ticket_creation_types import TicketEnrichmentOutput  # type: ignore
except Exception:  # pragma: no cover
    # During certain import orders in tests, fallback to late import inside methods
    TicketEnrichmentOutput = None  # type: ignore

class TicketCreationBranchMixin:
    logger: logging.Logger


    def _enhanced_slot_extract(self, state: Dict[str, Any]):  # -> TicketEnrichmentOutput
        text = state.get("message", "")
        existing_context = state.get("ticket_context", {})

        if not getattr(self, "has_llm", False):
            # Enhanced fallback mode with better keyword detection
            desc = text.replace("new ticket:", "").replace("create ticket:", "").strip()

            # Start with existing context if available
            enhanced_context = existing_context.copy() if existing_context else {}

            # Update description if we have new content
            if desc and len(desc) >= 5:
                enhanced_context["description"] = desc

            # Enhanced keyword detection for issue type
            text_lower = text.lower()
            if not enhanced_context.get("issue_type"):
                if any(word in text_lower for word in ["incident", "problem", "error", "broken", "not working", "down", "issue", "failed", "crash"]):
                    enhanced_context["issue_type"] = "Incident"
                elif any(word in text_lower for word in ["request", "need", "access", "setup", "install", "new", "create", "add"]):
                    enhanced_context["issue_type"] = "Service Request"

            # Enhanced severity detection
            if not enhanced_context.get("severity"):
                if any(word in text_lower for word in ["critical", "urgent", "high", "emergency", "asap", "immediately", "priority"]):
                    enhanced_context["severity"] = "High"
                elif any(word in text_lower for word in ["medium", "normal", "regular", "moderate"]):
                    enhanced_context["severity"] = "Medium"
                elif any(word in text_lower for word in ["low", "minor", "small", "later", "when possible"]):
                    enhanced_context["severity"] = "Low"

            # Enhanced system detection
            if not enhanced_context.get("affected_system"):
                if any(word in text_lower for word in ["email", "outlook", "mail", "smtp", "exchange"]):
                    enhanced_context["affected_system"] = "Email System"
                elif any(word in text_lower for word in ["network", "internet", "wifi", "connection", "vpn"]):
                    enhanced_context["affected_system"] = "Network"
                elif any(word in text_lower for word in ["printer", "print", "scan"]):
                    enhanced_context["affected_system"] = "Printer"
                elif any(word in text_lower for word in ["software", "app", "application", "program"]):
                    enhanced_context["affected_system"] = "Software"

            # Determine what's missing
            required_fields = ["description", "issue_type", "severity", "affected_system"]
            missing = [field for field in required_fields if not enhanced_context.get(field)]

            # Generate appropriate questions
            questions = []
            if "description" in missing:
                questions.append("What's the issue?")
            if "issue_type" in missing:
                questions.append("Is this an incident (broken) or request (need something)?")
            if "severity" in missing:
                questions.append("Impact level: Low, Medium, High, or Critical?")
            if "affected_system" in missing:
                questions.append("Which system: Email, Network, Printer, Software, or Other?")

            # Late import to avoid module order issues
            if TicketEnrichmentOutput is None:
                from .ticket_creation_types import TicketEnrichmentOutput as _TEO  # type: ignore
            else:
                _TEO = TicketEnrichmentOutput  # type: ignore

            return _TEO(
                description=enhanced_context.get("description", ""),
                issue_type=enhanced_context.get("issue_type"),
                severity=enhanced_context.get("severity"),
                affected_system=enhanced_context.get("affected_system"),
                missing_required_info=missing,
                is_complete=len(missing) == 0,
                follow_up_questions=questions[:3] if questions else []  # Limit to 3 questions max
            )

        # Build context from previous conversation turns
        context_parts = []
        if existing_context:
            if existing_context.get("description"):
                context_parts.append(f"Previous description: {existing_context['description']}")
            if existing_context.get("issue_type"):
                context_parts.append(f"Issue type: {existing_context['issue_type']}")
            if existing_context.get("severity"):
                context_parts.append(f"Severity: {existing_context['severity']}")
            if existing_context.get("affected_system"):
                context_parts.append(f"Affected system: {existing_context['affected_system']}")

        context_text = "\n".join(context_parts) if context_parts else "No previous context"

        # Late import for type
        if TicketEnrichmentOutput is None:
            from .ticket_creation_types import TicketEnrichmentOutput as _TEO  # type: ignore
        else:
            _TEO = TicketEnrichmentOutput  # type: ignore

        prompt = ChatPromptTemplate.from_messages([
            (
                "system",
                """
                You are a smart IT ticket creation assistant. Extract and validate ticket information from user messages.
                
                REQUIRED FIELDS (must be present for ticket creation):
                - description: Clear, detailed description of the issue (minimum 20 characters)
                - issue_type: One of [Bug, Incident, Service Request, Change, Outage, Feature Request]
                - severity: One of [Low, Medium, High, Critical]
                - affected_system: One of [CRM, ERP, Email System, Database, Network, Web Portal, Mobile App, API, Authentication Service, Reporting Module]
                
                CLASSIFICATION GUIDELINES:
                - Bug: Software defects, unexpected behavior, UI issues
                - Incident: Service disruptions, system failures, urgent operational issues
                - Service Request: New access, configuration changes, routine requests
                - Change: System modifications, updates, patches
                - Outage: Service unavailable, downtime, connectivity issues
                - Feature Request: New functionality, enhancements
                
                SEVERITY GUIDELINES:
                - Critical: Production down, security breach, data loss, system-wide impact
                - High: Major functionality broken, significant user impact, urgent business need
                - Medium: Important features affected, moderate impact, affects multiple users
                - Low: Minor issues, cosmetic problems, affects few users
                
                SYSTEM MAPPING (keywords to systems):
                - login, auth, password, token, SSO → Authentication Service
                - email, mail, messaging, notifications → Email System
                - database, data, query, backup, migration → Database
                - network, connectivity, VPN, DNS, firewall → Network
                - website, portal, web, browser, UI → Web Portal
                - mobile, app, phone, GPS, offline → Mobile App
                - API, endpoint, integration, webhook → API
                - customer, contact, sales, CRM → CRM
                - finance, invoice, purchase, ERP → ERP
                - report, analytics, dashboard → Reporting Module
                
                Output JSON with:
                - description: Combined/improved description from all conversation
                - issue_type: Classified type or null if unclear
                - severity: Classified severity or null if unclear  
                - affected_system: Identified system or null if unclear
                - missing_required_info: List of still-missing required fields
                - follow_up_questions: Specific questions to gather missing info (max 3)
                - is_complete: true if all required fields present and validated
                
                Be specific in follow-up questions. Ask for concrete details that help classification.
                """.strip(),
            ),
            ("user", "Previous context:\n{context}\n\nNew message: {input}")
        ])

        try:
            chain = prompt | self._llm().with_structured_output(_TEO)  # type: ignore
            result = chain.invoke({"context": context_text, "input": text})  # type: ignore
            self.logger.info("_enhanced_slot_extract[llm]: complete=%s missing=%s", 
                           result.is_complete, len(result.missing_required_info))
            return result
        except Exception as e:
            self.logger.warning("_enhanced_slot_extract failed: %s, using fallback", e)
            # Fallback with basic extraction
            desc = text.strip()
            missing = ["description", "issue_type", "severity", "affected_system"] if len(desc) < 20 else []
            return _TEO(
                description=desc,
                missing_required_info=missing,
                is_complete=False,
                follow_up_questions=["Could you provide more details about the issue?"]
            )

    # ---------- Internal helpers (no behavior change) ----------
    def _apply_extraction_to_context(self, ticket_context: Dict[str, Any], extraction_result, *, mode: str) -> bool:
        """Apply extracted fields to the working context.
        mode: 'slot' for first pass; 'loop' for iterative updates.
        Returns True if any field changed.
        """
        updated = False
        # Description handling mirrors current behavior in each node
        if getattr(extraction_result, "description", None):
            new_desc = extraction_result.description.strip()
            if mode == "slot":
                # slot_filler assigns when present
                ticket_context["description"] = extraction_result.description
                updated = True
            else:  # loop
                ticket_context["description"] = new_desc
                updated = True

        if getattr(extraction_result, "issue_type", None):
            ticket_context["issue_type"] = extraction_result.issue_type
            updated = True
        if getattr(extraction_result, "severity", None):
            ticket_context["severity"] = extraction_result.severity
            updated = True
        if getattr(extraction_result, "affected_system", None):
            ticket_context["affected_system"] = extraction_result.affected_system
            updated = True
        return updated

    def _compute_missing_fields(self, ticket_context: Dict[str, Any]) -> List[str]:
        required_fields = ["description", "issue_type", "severity", "affected_system"]
        missing: List[str] = []
        for field in required_fields:
            value = ticket_context.get(field)
            if not value or (field == "description" and len(str(value).strip()) < 20):
                missing.append(field)
        return missing

    def _build_questions_response(self, *, questions: List[str], progress_text: str, header_variant: str, updated: bool, turn: int, cancel_hint: str) -> str:
        parts: List[str] = []
        if header_variant == "slot":
            parts.append("🎫 Creating your ticket...")
        elif updated and turn > 1:
            parts.append("✅ Got it!")

        if questions:
            if len(questions) == 1:
                parts.append(f"❓ {questions[0]}")
            else:
                parts.append("❓ " + ("I need a few details:" if header_variant == "slot" else "Quick questions:"))
                for i, q in enumerate(questions, 1):
                    parts.append(f"  {i}. {q}")

        parts.append("")
        parts.append(progress_text)
        parts.append("\n" + cancel_hint)
        return "\n".join(parts)

    def _generate_progress_indicator(self, ticket_context: Dict[str, Any]) -> str:
        required_fields = {
            "description": "📝 Description",
            "issue_type": "🏷️ Type", 
            "severity": "⚠️ Severity",
            "affected_system": "🖥️ System"
        }
        progress_items: List[str] = []
        completed_count = 0
        for field_key, field_label in required_fields.items():
            value = ticket_context.get(field_key)
            if value and len(str(value).strip()) > 0:
                progress_items.append(f"✅ {field_label}")
                completed_count += 1
            else:
                progress_items.append(f"⭕ {field_label}")
        total_fields = len(required_fields)
        percentage = (completed_count / total_fields) * 100
        progress_bar = "▓" * (completed_count * 2) + "░" * ((total_fields - completed_count) * 2)
        return f"📋 Progress [{progress_bar}] {completed_count}/{total_fields} ({percentage:.0f}%)\n" + " | ".join(progress_items)

    def _generate_concise_questions(self, missing_fields: List[str], ticket_context: Dict[str, Any]) -> List[str]:
        if not getattr(self, "has_llm", False):
            questions: List[str] = []
            for field in missing_fields:
                if field == "description":
                    questions.append("What's the issue?")
                elif field == "issue_type":
                    questions.append("Is this an incident (broken) or request (need something)?")
                elif field == "severity":
                    questions.append("Impact level: Low, Medium, High, or Critical?")
                elif field == "affected_system":
                    questions.append("Which system: Email, Network, Printer, Software, or Other?")
            return questions[:3]

        try:
            context_info: List[str] = []
            if ticket_context.get("description"):
                context_info.append(f"Current description: {ticket_context['description']}")
            if ticket_context.get("issue_type"):
                context_info.append(f"Issue type: {ticket_context['issue_type']}")
            if ticket_context.get("severity"):
                context_info.append(f"Severity: {ticket_context['severity']}")
            if ticket_context.get("affected_system"):
                context_info.append(f"Affected system: {ticket_context['affected_system']}")
            context_str = "\n".join(context_info) if context_info else "No previous context available."

            # Local structured output class
            try:
                from langchain_core.pydantic_v1 import BaseModel, Field  # type: ignore
            except Exception:  # pragma: no cover
                from pydantic import BaseModel, Field  # type: ignore

            class QuestionsOnly(BaseModel):  # type: ignore
                questions: List[str] = Field(default_factory=list)  # type: ignore

            prompt = ChatPromptTemplate.from_messages([
                (
                    "system",
                    (
                        "Return only JSON with key 'questions' as an array of concise questions. "
                        "Ask at most {max_q} questions. Each question must be <= 15 words and target a missing field."
                    ).strip(),
                ),
                (
                    "user",
                    "Context:\n{context}\n\nMissing fields: {missing}\n\nGenerate targeted questions."
                ),
            ])

            chain = prompt | self._llm().with_structured_output(QuestionsOnly)  # type: ignore
            out = chain.invoke({  # type: ignore
                "context": context_str,
                "missing": ", ".join(missing_fields),
                "max_q": min(3, len(missing_fields)),
            })
            qs = [q.strip() for q in (getattr(out, "questions", []) or []) if q.strip()]
            return qs[:3]

        except Exception as e:
            self.logger.error("Error generating LLM questions: %s", e)
            simple_questions: List[str] = []
            for field in missing_fields[:3]:
                if field == "description":
                    simple_questions.append("What's the issue?")
                elif field == "issue_type":
                    simple_questions.append("Incident or service request?")
                elif field == "severity":
                    simple_questions.append("Impact level?")
                elif field == "affected_system":
                    simple_questions.append("Which system?")
            return simple_questions

    def node_ticket_slot_filler(self, state: Dict[str, Any]) -> Dict[str, Any]:
        self.logger.debug("node_slot_filler: enter")
        state.update({"conversation_turn": 0, "ticket_context": {}, "collected_info": []})
        extraction_result = self._enhanced_slot_extract(state)
        ticket_context: Dict[str, Any] = {}
        self._apply_extraction_to_context(ticket_context, extraction_result, mode="slot")
        state.update({"ticket_context": ticket_context, "conversation_turn": 1})
        missing_fields = self._compute_missing_fields(ticket_context)
        if not missing_fields:
            return self._create_ticket_from_context(state)
        progress_text = self._generate_progress_indicator(ticket_context)
        questions = self._generate_concise_questions(missing_fields, ticket_context)
        response_text = self._build_questions_response(
            questions=questions,
            progress_text=progress_text,
            header_variant="slot",
            updated=False,
            turn=1,
            cancel_hint="💡 Type 'cancel' to abort",
        )
        state.update({
            "response": response_text,
            "type": "clarification_needed",
            "next_expected": "awaiting_ticket_details"
        })
        return state

    def node_ticket_creation_loop(self, state: Dict[str, Any]) -> Dict[str, Any]:
        self.logger.debug("node_ticket_creation_loop: enter")
        message = state.get("message", "").strip()
        if message.lower() in ["cancel", "abort", "stop", "quit", "nevermind"]:
            state.update({
                "response": "❌ Ticket creation cancelled.",
                "type": "ticket_cancelled",
                "next_expected": None,
                "ticket_context": {},
                "conversation_turn": 0,
                "collected_info": []
            })
            return state
        turn = state.get("conversation_turn", 0) + 1
        ticket_context = state.get("ticket_context", {})
        extraction_result = self._enhanced_slot_extract(state)
        updated = self._apply_extraction_to_context(ticket_context, extraction_result, mode="loop")
        state.update({"conversation_turn": turn, "ticket_context": ticket_context})
        missing_fields = self._compute_missing_fields(ticket_context)
        if not missing_fields:
            return self._create_ticket_from_context(state)
        progress_text = self._generate_progress_indicator(ticket_context)
        questions = self._generate_concise_questions(missing_fields, ticket_context)
        response_text = self._build_questions_response(
            questions=questions,
            progress_text=progress_text,
            header_variant="loop",
            updated=updated,
            turn=turn,
            cancel_hint="💡 Type 'cancel' to abort ticket creation",
        )
        state.update({
            "response": response_text,
            "type": "clarification_needed",
            "next_expected": "awaiting_ticket_details"
        })
        return state

    def _create_ticket_from_context(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """Create ticket from collected context information (moved from AgenticChat)."""
        # Late imports to avoid circulars
        try:
            from app.models.ticket import Ticket  # type: ignore
        except Exception:  # pragma: no cover
            Ticket = None  # type: ignore

        ticket_context = state.get("ticket_context", {})

        # Load existing tickets to generate ID
        tickets = self.processor.load_tickets()  # type: ignore[attr-defined]
        new_no = f"TICKET-{len(tickets)+1:04d}"

        # Create ticket with collected information
        ticket_data = {
            "ticket_no": new_no,
            "description": ticket_context.get("description", ""),
            "status": "open",
            "issue_type": ticket_context.get("issue_type"),
            "severity": ticket_context.get("severity"),
            "affected_system": ticket_context.get("affected_system"),
            "confidence_scores": ticket_context.get("confidence_scores", {}),
            "created_at": datetime.now().isoformat(),
            "updated_at": datetime.now().isoformat(),
            "processed": False,
        }

        # Create and save ticket
        t = Ticket.from_dict(ticket_data) if Ticket else ticket_data  # type: ignore
        tickets.append(t)
        self.processor.save_tickets(tickets)  # type: ignore[attr-defined]

        # Build confirmation message
        desc = t.description if Ticket else ticket_data.get("description", "")  # type: ignore
        issue_type = t.issue_type if Ticket else ticket_data.get("issue_type")  # type: ignore
        severity = t.severity if Ticket else ticket_data.get("severity")  # type: ignore
        affected_system = t.affected_system if Ticket else ticket_data.get("affected_system")  # type: ignore

        confirmation_parts = [
            f"✅ Ticket {new_no} created successfully!",
            "",
            f"📄 Description: {desc}",
            f"🏷️ Type: {issue_type}",
            f"⚠️ Severity: {severity}",
            f"🖥️ System: {affected_system}",
            f"📅 Created: {datetime.now().strftime('%Y-%m-%d %H:%M')}",
            "",
            "Your ticket has been submitted to the IT team for review and assignment.",
        ]

        state.update({
            "response": "\n".join(confirmation_parts),
            "type": "ticket_created",
            "ticket_id": new_no,
            "next_expected": None,
            # Clear conversation state
            "ticket_context": {},
            "conversation_turn": 0,
            "collected_info": [],
        })

        self.logger.info(
            "_create_ticket_from_context: created=%s type=%s severity=%s",
            new_no,
            issue_type,
            severity,
        )
        return state
