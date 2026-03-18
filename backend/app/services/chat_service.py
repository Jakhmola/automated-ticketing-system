"""
Chat service for handling user interactions
"""
import json
from typing import Dict, Any, List
from datetime import datetime
from app.services.ticket_processor import TicketProcessor
from app.models.ticket import Ticket, ReviewComment
from app.services.agent_graph import get_agent


class ChatService:
    """Service for handling chat interactions"""
    
    def __init__(self):
        self.ticket_processor = TicketProcessor()
    
    def process_message(self, message: str, user: str = "user") -> Dict[str, Any]:
        """Process incoming chat message through the agent graph (fallback to legacy)."""
        try:
            agent = get_agent()
            result = agent.run(message=message, user=user)
            # Ensure required keys
            result.setdefault("response", "")
            result.setdefault("type", "help")
            return result
        except Exception:
            # Fallback to legacy behavior if graph fails
            message_lower = message.lower().strip()
            if self.is_ticket_creation(message_lower):
                return self.handle_ticket_creation(message, user)
            elif self.is_status_query(message_lower):
                return self.handle_status_query(message_lower)
            elif self.is_review_action(message_lower):
                return self.handle_review_action(message, user)
            else:
                return self.handle_general_query(message)
    
    def is_ticket_creation(self, message: str) -> bool:
        """Detect if message is for creating a new ticket"""
        creation_keywords = ["new ticket", "create ticket", "report", "issue", "problem", "bug"]
        return any(keyword in message for keyword in creation_keywords)
    
    def is_status_query(self, message: str) -> bool:
        """Detect if message is asking for ticket status"""
        status_keywords = ["show", "list", "status", "tickets", "open", "closed", "severity"]
        return any(keyword in message for keyword in status_keywords)
    
    def is_review_action(self, message: str) -> bool:
        """Detect if message is a review action"""
        review_keywords = ["approve", "reject", "edit", "review"]
        return any(keyword in message for keyword in review_keywords)
    
    def handle_ticket_creation(self, message: str, user: str) -> Dict[str, Any]:
        """Handle ticket creation request"""
        # Extract description from message
        description = message.replace("new ticket:", "").replace("create ticket:", "").strip()
        
        if len(description) < 10:
            return {
                "response": "Please provide more details about the issue you're experiencing.",
                "type": "clarification_needed"
            }
        
        # Create new ticket
        tickets = self.ticket_processor.load_tickets()
        new_ticket_no = f"TICKET-{len(tickets) + 1:04d}"
        
        new_ticket = Ticket(
            ticket_no=new_ticket_no,
            description=description,
            status="open"
        )
        
        tickets.append(new_ticket)
        self.ticket_processor.save_tickets(tickets)
        
        return {
            "response": f"Ticket {new_ticket_no} created! Description: {description}",
            "type": "ticket_created",
            "ticket_id": new_ticket_no,
            "tickets": [new_ticket.to_dict()]
        }
    
    def handle_status_query(self, message: str) -> Dict[str, Any]:
        """Handle status query request"""
        if "high" in message and "severity" in message:
            tickets = self.ticket_processor.get_tickets_by_severity("High")
            if tickets:
                ticket_list = "\n".join([
                    f"#{ticket.ticket_no} – \"{ticket.description[:100]}...\""
                    for ticket in tickets[:5]  # Limit to 5 tickets
                ])
                return {
                    "response": f"Here are your High-severity tickets:\n{ticket_list}",
                    "type": "ticket_list",
                    "tickets": [ticket.to_dict() for ticket in tickets[:5]]
                }
            else:
                return {
                    "response": "No High-severity tickets found.",
                    "type": "ticket_list",
                    "tickets": []
                }
        
        elif "open" in message:
            tickets = self.ticket_processor.get_tickets_by_status("open")
            if tickets:
                ticket_list = "\n".join([
                    f"#{ticket.ticket_no} – \"{ticket.description[:100]}...\""
                    for ticket in tickets[:5]  # Limit to 5 tickets
                ])
                return {
                    "response": f"Here are your open tickets:\n{ticket_list}",
                    "type": "ticket_list",
                    "tickets": [ticket.to_dict() for ticket in tickets[:5]]
                }
            else:
                return {
                    "response": "No open tickets found.",
                    "type": "ticket_list",
                    "tickets": []
                }
        
        elif "needs-review" in message or "review" in message:
            tickets = self.ticket_processor.get_tickets_by_status("needs-review")
            if tickets:
                ticket_list = "\n".join([
                    f"#{ticket.ticket_no} – \"{ticket.description[:100]}...\""
                    for ticket in tickets[:5]
                ])
                return {
                    "response": f"Here are tickets needing review:\n{ticket_list}",
                    "type": "ticket_list",
                    "tickets": [ticket.to_dict() for ticket in tickets[:5]]
                }
            else:
                return {
                    "response": "No tickets need review.",
                    "type": "ticket_list",
                    "tickets": []
                }
        
        return {
            "response": "I can help you with ticket status. Try asking 'show open tickets' or 'show high severity tickets'.",
            "type": "help"
        }
    
    def handle_review_action(self, message: str, user: str) -> Dict[str, Any]:
        """Handle review action (approve/reject/edit)"""
        # Extract ticket number and action
        words = message.split()
        action = None
        ticket_id = None
        
        for word in words:
            if word.lower() in ["approve", "reject", "edit"]:
                action = word.lower()
            elif word.startswith("TICKET-") or word.startswith("#"):
                ticket_id = word.replace("#", "")
        
        if not action or not ticket_id:
            return {
                "response": "Please specify the action (approve/reject/edit) and ticket number. Example: 'approve TICKET-0001'",
                "type": "clarification_needed"
            }
        
        # Find the ticket
        tickets = self.ticket_processor.load_tickets()
        target_ticket = None
        for ticket in tickets:
            if ticket.ticket_no == ticket_id:
                target_ticket = ticket
                break
        
        if not target_ticket:
            return {
                "response": f"Ticket {ticket_id} not found.",
                "type": "error"
            }
        
        if target_ticket.status != "needs-review":
            return {
                "response": f"Ticket {ticket_id} is not in review status.",
                "type": "error"
            }
        
        return {
            "response": f"Please provide comments describing what changed, why, and the steps to resolve for ticket {ticket_id}.",
            "type": "comment_request",
            "ticket_id": ticket_id,
            "action": action
        }
    
    def handle_comment_validation(self, comment: str, ticket_id: str, action: str, user: str) -> Dict[str, Any]:
        """Delegate review comment validation to the agent for consistency."""
        try:
            agent = get_agent()
            result = agent.run(message=comment, user=user, ticket_id=ticket_id, action=action)
            result.setdefault("response", "")
            result.setdefault("type", "comment_invalid")
            return result
        except Exception:
            # Legacy fallback
            # ... existing validation/logging kept as last resort ...
            if len(comment.split()) < 15:
                return {
                    "response": "Comments must be at least 15 words. Please provide more details about what changed, why, and steps to resolve.",
                    "type": "comment_invalid"
                }
            required_elements = ["what", "why", "step"]
            if not any(e in comment.lower() for e in required_elements):
                return {
                    "response": "Please ensure your comment includes what changed, why it was changed, and at least one actionable step.",
                    "type": "comment_invalid"
                }
            review_comment = ReviewComment(
                summary=comment[:200] + ("..." if len(comment) > 200 else ""),
                resolution_steps=comment,
                ticket_id=ticket_id,
                user=user,
                timestamp=datetime.now().isoformat(),
                action=action
            )
            self.save_review_comment(review_comment)
            tickets = self.ticket_processor.load_tickets()
            for t in tickets:
                if t.ticket_no == ticket_id:
                    if action == "approve":
                        t.status = "approved"
                    elif action == "reject":
                        t.status = "rejected"
                    elif action == "edit":
                        t.status = "edited"
                    # Persist review metadata
                    t.last_review_summary = review_comment.summary
                    t.last_resolution_steps = review_comment.resolution_steps
                    t.last_review_action = review_comment.action
                    t.last_reviewed_by = review_comment.user
                    t.last_reviewed_at = review_comment.timestamp
                    t.updated_at = datetime.now().isoformat()
                    break
            self.ticket_processor.save_tickets(tickets)
            updated_ticket = next((x for x in tickets if x.ticket_no == ticket_id), None)
            return {
                "response": f"Your comments are valid. Ticket {ticket_id} marked as {action.upper()}. Summary and resolution steps have been recorded.",
                "type": "comment_processed",
                "ticket_id": ticket_id,
                "action": action,
                "tickets": [updated_ticket.to_dict()] if updated_ticket else None
            }
    
    def save_review_comment(self, comment: ReviewComment) -> None:
        """Save review comment to memory.json"""
        memory_file = self.ticket_processor.memory_file
        
        try:
            with open(memory_file, 'r') as f:
                memory_data = json.load(f)
        except FileNotFoundError:
            memory_data = []
        
        memory_data.append(comment.to_dict())
        
        with open(memory_file, 'w') as f:
            json.dump(memory_data, f, indent=2)
    
    def handle_general_query(self, message: str) -> Dict[str, Any]:
        """Handle general queries"""
        return {
            "response": "I can help you with:\n- Creating tickets: 'New ticket: describe your issue'\n- Checking status: 'Show open tickets' or 'Show high severity tickets'\n- Reviewing tickets: 'Review TICKET-####' or 'Approve TICKET-####'",
            "type": "help"
        }
