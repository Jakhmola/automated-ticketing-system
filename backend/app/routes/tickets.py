"""Ticket API routes (FastAPI) with basic/dummy responses."""
from fastapi import APIRouter, HTTPException
from typing import List
from app.services.ticket_processor import TicketProcessor

router = APIRouter(tags=["tickets"])
ticket_processor = TicketProcessor()


@router.get("/tickets")
async def get_all_tickets():
    try:
        tickets = ticket_processor.load_tickets()
        return [t.to_dict() for t in tickets]
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/tickets/status/{status}")
async def get_tickets_by_status(status: str):
    try:
        tickets = ticket_processor.get_tickets_by_status(status)
        return [t.to_dict() for t in tickets]
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/tickets/severity/{severity}")
async def get_tickets_by_severity(severity: str):
    try:
        tickets = ticket_processor.get_tickets_by_severity(severity)
        return [t.to_dict() for t in tickets]
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/tickets/process")
async def process_tickets():
    try:
        ticket_processor.process_new_tickets()
        return {"message": "Tickets processed successfully"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
