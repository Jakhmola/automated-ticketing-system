"""
Ticket data model
"""
from dataclasses import dataclass, asdict
from typing import Optional, Dict, Any
from datetime import datetime
import json


@dataclass
class Ticket:
    """Ticket data model"""
    ticket_no: str
    description: str
    status: str = "open"
    issue_type: Optional[str] = None
    severity: Optional[str] = None
    affected_system: Optional[str] = None
    confidence_scores: Optional[Dict[str, float]] = None
    aggregate_confidence: Optional[float] = None
    proposed_fix: Optional[str] = None
    created_at: Optional[str] = None
    updated_at: Optional[str] = None
    processed: bool = False
    # Review metadata (persisted when a human action is taken)
    last_review_summary: Optional[str] = None
    last_resolution_steps: Optional[str] = None
    last_review_action: Optional[str] = None  # "approve", "edit", "reject"
    last_reviewed_by: Optional[str] = None
    last_reviewed_at: Optional[str] = None
    
    def __post_init__(self):
        if self.created_at is None:
            self.created_at = datetime.now().isoformat()
        self.updated_at = datetime.now().isoformat()
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert ticket to dictionary"""
        return asdict(self)
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'Ticket':
        """Create ticket from dictionary"""
        return cls(**data)


@dataclass
class ReviewComment:
    """Review comment data model"""
    summary: str
    resolution_steps: str
    ticket_id: str
    user: str
    timestamp: str
    action: str  # "approve", "edit", "reject"
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert review comment to dictionary"""
        return asdict(self)
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'ReviewComment':
        """Create review comment from dictionary"""
        return cls(**data)
