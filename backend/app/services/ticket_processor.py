"""
Ticket processing service using LLM for slot extraction
"""
import json
import os
from typing import List, Dict, Any, Optional
from datetime import datetime
import logging
from app.models.ticket import Ticket

# Prefer OpenAI 1.x client if available; fall back to mock
try:
    from openai import OpenAI  # type: ignore
except Exception:  # pragma: no cover
    OpenAI = None  # type: ignore


class TicketProcessor:
    """Service for processing tickets with LLM"""
    
    def __init__(self):
        self.logger = logging.getLogger("app.ticket_processor")
        # Resolve directories
        base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../..'))  # project root
        backend_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '../..'))   # backend/
        data_dir = os.path.join(base_dir, 'data')

        # Allow override via environment (absolute or relative). If relative, try both
        # project root and backend directory, prefer the one that exists.
        def _resolve_path(p: str, default_name: str) -> str:
            if not p:
                return os.path.join(data_dir, default_name)
            if os.path.isabs(p):
                return p
            cand1 = os.path.abspath(os.path.join(base_dir, p))
            if os.path.exists(cand1):
                return cand1
            cand2 = os.path.abspath(os.path.join(backend_dir, p))
            return cand2 if os.path.exists(cand2) else cand1

        tf = os.getenv('TICKETS_FILE')
        mf = os.getenv('MEMORY_FILE')
        self.tickets_file = _resolve_path(tf, 'tickets.json')
        self.memory_file = _resolve_path(mf, 'memory.json')

        # OpenAI setup
        self.openai_api_key = os.getenv('OPENAI_API_KEY')
        self._openai_client = None
        if self.openai_api_key and OpenAI is not None:
            try:
                self._openai_client = OpenAI(api_key=self.openai_api_key)
            except Exception as e:  # pragma: no cover
                self.logger.warning("Failed to init OpenAI client: %s", e)
                self._openai_client = None
        else:
            if not self.openai_api_key:
                self.logger.warning("OPENAI_API_KEY not set; using heuristic extraction and fix generation.")
    
    def load_tickets(self) -> List[Ticket]:
        """Load tickets from JSON file"""
        try:
            with open(self.tickets_file, 'r') as f:
                data = json.load(f)
                return [Ticket.from_dict(ticket) for ticket in data]
        except FileNotFoundError:
            return []
    
    def save_tickets(self, tickets: List[Ticket]) -> None:
        """Save tickets to JSON file"""
        with open(self.tickets_file, 'w') as f:
            json.dump([ticket.to_dict() for ticket in tickets], f, indent=2)
    
    def extract_slots(self, description: str) -> Dict[str, Any]:
        """Extract issue_type, severity, affected_system with per-slot confidence using LLM, with fallback."""
        # Fallback heuristic if no client
        if not self._openai_client:
            data = self._heuristic_extract(description)
            data["_source"] = "heuristic"
            data["_missing_keys"] = []
            data["_missing_scores"] = []
            self.logger.debug("extract_slots[heuristic]: %s", {
                "issue_type": data.get("issue_type"),
                "severity": data.get("severity"),
                "affected_system": data.get("affected_system"),
                "scores": data.get("confidence_scores", {}),
            })
            return data

        prompt = (
            "Analyze the IT ticket description and extract JSON with keys: "
            "issue_type in [Bug, Feature Request, Service Request, Incident, Change, Outage]; "
            "severity in [Low, Medium, High, Critical]; "
            "affected_system in [CRM, ERP, Email System, Database, Network, Web Portal, Mobile App, API, Reporting Module, Authentication Service]; "
            "confidence_scores as an object with numeric 0-100 for each field. Only JSON.\n\n"
            f"Description: {description}"
        )
        try:
            resp = self._openai_client.chat.completions.create(
                model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
                messages=[
                    {"role": "system", "content": "You output only valid JSON."},
                    {"role": "user", "content": prompt},
                ],
                temperature=0,
                timeout=15,
            )
            content = resp.choices[0].message.content or "{}"
            data = json.loads(content)
            # Mark source and check for missing items BEFORE defaulting
            data["_source"] = "llm"
            keys = ["issue_type", "severity", "affected_system"]
            missing_keys = [k for k in keys if k not in data or data.get(k) in (None, "")]
            cs = data.get("confidence_scores") if isinstance(data.get("confidence_scores"), dict) else {}
            missing_scores = [k for k in keys if k not in cs or cs.get(k) in (None, "")]
            data["_missing_keys"] = missing_keys
            data["_missing_scores"] = missing_scores
            if missing_keys or missing_scores:
                self.logger.warning(
                    "extract_slots[llm]: missing keys=%s, missing scores=%s; applying safe defaults",
                    missing_keys, missing_scores,
                )
            # Basic normalization
            data.setdefault("confidence_scores", {})
            for k in ["issue_type", "severity", "affected_system"]:
                if k not in data:
                    data[k] = None
                if k not in data["confidence_scores"]:
                    data["confidence_scores"][k] = 70.0
            # Log final normalized values at debug
            try:
                self.logger.debug(
                    "extract_slots[llm]: type=%s(%.1f) severity=%s(%.1f) system=%s(%.1f)",
                    data.get("issue_type"), float(data["confidence_scores"].get("issue_type", 0)),
                    data.get("severity"), float(data["confidence_scores"].get("severity", 0)),
                    data.get("affected_system"), float(data["confidence_scores"].get("affected_system", 0)),
                )
            except Exception:
                self.logger.debug("extract_slots[llm]: values=%r", data)
            return data
        except Exception as e:
            # Fail soft to heuristic
            self.logger.exception("OpenAI extract_slots failed, using fallback")
            data = self._heuristic_extract(description)
            data["_source"] = "heuristic"
            data["_missing_keys"] = []
            data["_missing_scores"] = []
            return data

    def _heuristic_extract(self, description: str) -> Dict[str, Any]:
        desc_low = description.lower()
        issue_type = (
            "Bug" if "bug" in desc_low else
            "Incident" if "incident" in desc_low else
            "Service Request" if "service request" in desc_low else
            "Change" if "change" in desc_low else
            "Outage" if "outage" in desc_low else
            "Incident"
        )
        severity = (
            "Critical" if "critical" in desc_low else
            "High" if "high" in desc_low else
            "Medium" if "medium" in desc_low else
            "Low" if "low" in desc_low else
            "Medium"
        )
        systems = [
            "CRM", "ERP", "Email System", "Database", "Network",
            "Web Portal", "Mobile App", "API", "Reporting Module", "Authentication Service"
        ]
        affected = next((s for s in systems if s.lower() in desc_low), "Web Portal")
        return {
            "issue_type": issue_type,
            "severity": severity,
            "affected_system": affected,
            "confidence_scores": {
                "issue_type": 80.0,
                "severity": 75.0,
                "affected_system": 85.0,
            },
        }
    
    def calculate_aggregate_confidence(self, confidence_scores: Dict[str, float]) -> float:
        """Calculate weighted average confidence score"""
        weights = {
            "issue_type": 0.3,
            "severity": 0.4,
            "affected_system": 0.3
        }
        
        total_score = sum(confidence_scores[key] * weights[key] for key in confidence_scores)
        return round(total_score, 2)
    
    def generate_proposed_fix(self, ticket: Ticket) -> str:
        """Generate a short proposed fix for high-confidence tickets with fallback."""
        base = (
            f"Proposed fix for {ticket.issue_type or 'issue'} in {ticket.affected_system or 'system'}: "
        )
        if not self._openai_client:
            return base + "Check logs, verify config, and restart the affected service if safe."
        prompt = (
            "Given this ticket, propose a concise, actionable fix (1-2 sentences).\n"
            f"Description: {ticket.description}\n"
            f"Issue Type: {ticket.issue_type}; Severity: {ticket.severity}; System: {ticket.affected_system}"
            f"Don't use any bold formatting."
        )
        try:
            resp = self._openai_client.chat.completions.create(
                model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
                messages=[
                    {"role": "system", "content": "Be concise and safe. Avoid destructive commands."},
                    {"role": "user", "content": prompt},
                ],
                temperature=0,
                timeout=15,
            )
            content = (resp.choices[0].message.content or "").strip()
            return base + content
        except Exception:
            self.logger.exception("OpenAI generate_proposed_fix failed, using fallback")
            return base + "Check logs, verify config, and restart the affected service if safe."
    
    def process_new_tickets(self) -> None:
        """Process new tickets that haven't been processed yet"""
        tickets = self.load_tickets()
        updated = False

        for ticket in tickets:
            if not ticket.processed:
                self.logger.info("Background processor: processing %s", ticket.ticket_no)

                # Extract slots using LLM
                extraction_result = self.extract_slots(ticket.description)
                # Highlight missing keys/scores from LLM before normalization (propagated via flags)
                if extraction_result.get("_source") == "llm":
                    miss_k = extraction_result.get("_missing_keys") or []
                    miss_s = extraction_result.get("_missing_scores") or []
                    if miss_k or miss_s:
                        self.logger.warning(
                            "Ticket %s: LLM response incomplete -> missing keys=%s, missing scores=%s",
                            ticket.ticket_no, miss_k, miss_s
                        )

                # Update ticket with extracted information
                ticket.issue_type = extraction_result["issue_type"]
                ticket.severity = extraction_result["severity"]
                ticket.affected_system = extraction_result["affected_system"]
                ticket.confidence_scores = extraction_result["confidence_scores"]
                ticket.aggregate_confidence = self.calculate_aggregate_confidence(
                    extraction_result["confidence_scores"]
                )

                # Log per-slot confidence scores clearly
                scores = extraction_result.get("confidence_scores", {})
                it_score = scores.get("issue_type")
                sev_score = scores.get("severity")
                sys_score = scores.get("affected_system")
                it_fmt = f"{it_score:.1f}" if isinstance(it_score, (int, float)) else "n/a"
                sev_fmt = f"{sev_score:.1f}" if isinstance(sev_score, (int, float)) else "n/a"
                sys_fmt = f"{sys_score:.1f}" if isinstance(sys_score, (int, float)) else "n/a"
                self.logger.info(
                    "Ticket %s scores: type=%s(%s), severity=%s(%s), system=%s(%s) -> aggregate=%.2f",
                    ticket.ticket_no,
                    ticket.issue_type, it_fmt,
                    ticket.severity, sev_fmt,
                    ticket.affected_system, sys_fmt,
                    ticket.aggregate_confidence,
                )

                # Decide whether to auto-resolve or escalate
                if ticket.aggregate_confidence >= 85.0:
                    ticket.proposed_fix = self.generate_proposed_fix(ticket)
                    ticket.status = "closed"
                    self.logger.info(
                        "Auto-resolved %s at %.2f%% confidence (type=%s, severity=%s, system=%s)",
                        ticket.ticket_no, ticket.aggregate_confidence, ticket.issue_type, ticket.severity, ticket.affected_system,
                    )
                else:
                    ticket.status = "needs-review"
                    self.logger.info(
                        "Escalated %s at %.2f%% confidence (type=%s, severity=%s, system=%s)",
                        ticket.ticket_no, ticket.aggregate_confidence, ticket.issue_type, ticket.severity, ticket.affected_system,
                    )

                ticket.processed = True
                ticket.updated_at = datetime.now().isoformat()
                updated = True

        if updated:
            self.save_tickets(tickets)
            self.logger.info("Processed tickets saved to %s", self.tickets_file)
    
    def get_tickets_by_status(self, status: str) -> List[Ticket]:
        """Get tickets filtered by status"""
        tickets = self.load_tickets()
        return [ticket for ticket in tickets if ticket.status == status]
    
    def get_tickets_by_severity(self, severity: str) -> List[Ticket]:
        """Get tickets filtered by severity"""
        tickets = self.load_tickets()
        return [ticket for ticket in tickets if ticket.severity == severity]
