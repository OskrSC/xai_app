"""Module M1: XAI Business

Explicabilidad para modelos tabulares usando SHAP, LIME, ELI5 + LLM.
"""
from core.registry import ModuleRegistry
from .module import M1Module

ModuleRegistry.register("m1", M1Module)