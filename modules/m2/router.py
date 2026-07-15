"""FastAPI router para el módulo m2."""
from fastapi import APIRouter, HTTPException, status
from loguru import logger
from .services import XAIVisionService

router = APIRouter(prefix="/m2", tags=["m2: XAI Vision"])
service = XAIVisionService()

@router.get("/")
async def root():
    return {"module": "m2", "name": "XAI Vision", "status": "active"}

# TODO: Agregar endpoints específicos (train, explain, narrate, etc.)
