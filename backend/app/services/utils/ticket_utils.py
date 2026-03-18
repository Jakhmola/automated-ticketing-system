from __future__ import annotations
from typing import Optional, List
import re
from datetime import datetime

from app.models.ticket import Ticket
from app.services.ticket_processor import TicketProcessor


def normalize_ticket_id_in_text(text: str) -> Optional[str]:
    """Normalize any ticket reference in free text to canonical form TICKET-####.
    Accepts patterns like '#5', 'ticket 5', 'ticket-5', 'TICKET-0005', or just '5'.
    Does not change existing TICKET-#### if already present.
    """
    if not text:
        return None
    # Exact canonical id
    m = re.search(r"\bTICKET-(\d{4,})\b", text, flags=re.IGNORECASE)
    if m:
        num = int(m.group(1))
        return f"TICKET-{num:04d}"
    # Loose forms: '#5' or 'ticket 5' or 'ticket-5' or 'ticket no. 5' or 'ticket number 5'
    m = re.search(r"(?:#|ticket\s*(?:no\.?|number)?\s*-?\s*)(\d{1,5})\b", text, flags=re.IGNORECASE)
    if m:
        num = int(m.group(1))
        return f"TICKET-{num:04d}"
    # Standalone number (if the entire string is just a number)
    if text.strip().isdigit():
        num = int(text.strip())
        return f"TICKET-{num:04d}"
    return None


def set_proposed_fix_and_save(processor: TicketProcessor, tickets: List[Ticket], target: Ticket, fix: str) -> None:
    """Set the proposed fix on the matching ticket and persist via processor."""
    for tk in tickets:
        if tk.ticket_no == target.ticket_no:
            tk.proposed_fix = fix
            tk.updated_at = datetime.now().isoformat()
            break
    processor.save_tickets(tickets)
