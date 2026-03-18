import os
import json
from fastapi.testclient import TestClient
from app import app

def test_help_and_create_ticket(tmp_path, monkeypatch):
    client = TestClient(app)
    # Ensure OPENAI is off for deterministic fallback
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    # 1. Help GET
    r = client.get("/api/chat")
    assert r.status_code == 200

    # 2. Create ticket
    payload = {"message": "New ticket: The billing page freezes when I click Apply Discount.", "user": "tester"}
    r = client.post("/api/chat", json=payload)
    assert r.status_code == 200
    data = r.json()
    assert data["type"] in ("ticket_created", "clarification_needed")

    # 3. List tickets
    r = client.get("/api/tickets")
    assert r.status_code == 200
    tickets = r.json()
    assert isinstance(tickets, list)
    assert len(tickets) >= 1


def test_review_comment_flow(monkeypatch):
    client = TestClient(app)
    # Disable real LLM for deterministic fallback
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    # Pick a ticket and set to needs-review
    from app.services.ticket_processor import TicketProcessor
    tp = TicketProcessor()
    tickets = tp.load_tickets()
    assert tickets, "tickets.json should have initial tickets"
    target = tickets[0]
    target.status = "needs-review"
    tp.save_tickets(tickets)

    # Invalid comment (too short)
    payload = {
        "message": "Looks fine",
        "user": "tester",
        "ticket_id": target.ticket_no,
        "action": "approve",
    }
    r = client.post("/api/chat", json=payload)
    assert r.status_code == 200
    data = r.json()
    assert data["type"] == "comment_invalid"

    # Valid comment
    valid_text = (
        "What changed: fixed the null pointer. Why: incorrect guard. Steps: 1) reproduce 2) apply patch 3) verify."
    )
    payload["message"] = valid_text
    r = client.post("/api/chat", json=payload)
    assert r.status_code == 200
    data = r.json()
    assert data["type"] == "comment_processed"
