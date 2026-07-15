"""Módulo m2: XAI Vision."""
from core.registry import ModuleRegistry
from .module import XAIVisionModule
from .services import XAIVisionService

ModuleRegistry.register("m2", XAIVisionModule)

__all__ = ["XAIVisionModule", "XAIVisionService"]
