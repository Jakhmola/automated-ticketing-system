"""FastAPI entry point with background ticket processor and structured logging."""
import os
import asyncio
import logging
from dotenv import load_dotenv

# Load environment variables first before importing other modules
load_dotenv()

import uvicorn
from app import app
from app.services.ticket_processor import TicketProcessor
from app.logging_config import setup_logging

setup_logging()
logger = logging.getLogger("app.main")


async def ticket_processor_loop(initial_delay: float = 1.0):
    """Periodically process tickets in a background thread so the event loop isn't blocked."""
    # Let the server finish starting up before heavy background work
    if initial_delay and initial_delay > 0:
        await asyncio.sleep(initial_delay)
    processor = TicketProcessor()
    logger.info("Background ticket processor started (interval=120s)")
    while True:
        try:
            # Run blocking processing in a thread to avoid blocking the event loop
            await asyncio.to_thread(processor.process_new_tickets)
        except Exception:
            logger.exception("Error in ticket processor")
        await asyncio.sleep(1200000)


@app.on_event("startup")
async def startup_event():
    asyncio.create_task(ticket_processor_loop(initial_delay=1.0))


if __name__ == "__main__":
    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", 8000))
    logger.info("Starting server on %s:%s", host, port)
    uvicorn.run("main:app", host=host, port=port, reload=True)
