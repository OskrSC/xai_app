# core/registry.py
"""Registro dinámico de módulos."""
from typing import Dict, Type, Optional
from core.base_module import BaseModule

class ModuleRegistry:
    _modules: Dict[str, Type[BaseModule]] = {}
    _module_names: Dict[str, str] = {}

    @classmethod
    def register(cls, module_id: str, module_class: Type[BaseModule]):
        """Registra una clase de módulo con su ID."""
        cls._modules[module_id] = module_class
        # Almacena el nombre del módulo (instanciando para obtener el property)
        try:
            name = module_class().module_name
        except Exception:
            name = module_id
        cls._module_names[module_id] = name

    @classmethod
    def get(cls, module_id: str) -> Optional[Type[BaseModule]]:
        return cls._modules.get(module_id)

    @classmethod
    def list_modules(cls) -> Dict[str, str]:
        """Retorna un diccionario {id: nombre} de todos los módulos registrados."""
        return cls._module_names.copy()

    @classmethod
    def instantiate(cls, module_id: str, **kwargs) -> Optional[BaseModule]:
        module_cls = cls.get(module_id)
        if module_cls:
            return module_cls(**kwargs)
        return None