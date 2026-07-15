#!/usr/bin/env python3
"""
Generador de nuevos módulos para el portafolio XAI.
Uso: python scripts/create_module.py --id m2 --name "XAI Vision" --description "Explicabilidad en imágenes"
"""
import os
import sys
import argparse
from pathlib import Path
from typing import Dict

TEMPLATES: Dict[str, str] = {
    "__init__.py": '''"""Módulo {module_id}: {module_name}."""
from core.registry import ModuleRegistry
from .module import {class_name}Module
from .services import {class_name}Service

ModuleRegistry.register("{module_id}", {class_name}Module)

__all__ = ["{class_name}Module", "{class_name}Service"]
''',

    "module.py": '''"""Implementación del módulo {module_id} usando BaseModule."""
from typing import Dict, Any, Optional
from loguru import logger
from core.base_module import BaseModule
from .services import {class_name}Service

class {class_name}Module(BaseModule):
    @property
    def module_id(self) -> str:
        return "{module_id}"

    @property
    def module_name(self) -> str:
        return "{module_name}"

    def __init__(self):
        self.service = {class_name}Service()

    def train(self, dataset: str, model: str, **kwargs) -> Dict[str, Any]:
        return self.service.train(dataset, model, **kwargs)

    def explain(self, dataset: str, model: str, methods: list, **kwargs) -> Dict[str, Any]:
        return self.service.explain(dataset, model, methods, **kwargs)

    def narrate(self, dataset: str, model: str, level: str = "full", **kwargs) -> Dict[str, Any]:
        return self.service.narrate(dataset, model, level, **kwargs)

    def get_available_datasets(self) -> list:
        from .config import {class_name}Config
        return list({class_name}Config.DATASETS.keys())

    def get_available_models(self) -> list:
        from .config import {class_name}Config
        return list({class_name}Config.MODELS.keys())
''',

    "services.py": '''"""Servicios del módulo {module_id}."""
from typing import Dict, Any, List, Optional
from loguru import logger

class {class_name}Service:
    """Servicio principal del módulo {module_id}."""

    def __init__(self):
        pass

    def train(self, dataset: str, model: str, **kwargs) -> Dict[str, Any]:
        logger.info(f"Entrenando {{model}} en {{dataset}} para {module_id}")
        # TODO: Implementar lógica de entrenamiento
        return {{"status": "pending", "message": "Implementación pendiente"}}

    def explain(self, dataset: str, model: str, methods: list, **kwargs) -> Dict[str, Any]:
        logger.info(f"Explicando {{model}} en {{dataset}} con {{methods}}")
        # TODO: Implementar lógica de explicabilidad
        return {{"status": "pending", "message": "Implementación pendiente"}}

    def narrate(self, dataset: str, model: str, level: str = "full", **kwargs) -> Dict[str, Any]:
        logger.info(f"Narrando {{model}} en {{dataset}} (nivel {{level}})")
        # TODO: Implementar lógica de narrativas
        return {{"status": "pending", "message": "Implementación pendiente"}}
''',

    "config.py": '''"""Configuración del módulo {module_id}."""
from dataclasses import dataclass, field
from typing import Dict, List, Literal

@dataclass
class DatasetConfig:
    name: str
    task: Literal["classification", "regression"]
    target_column: str
    categorical_features: List[str] = field(default_factory=list)
    description: str = ""

@dataclass
class ModelConfig:
    name: str
    model_type: str
    hyperparameters: Dict = field(default_factory=dict)
    description: str = ""

class {class_name}Config:
    """Configuración central del módulo {module_id}."""

    DATASETS: Dict[str, DatasetConfig] = {{
        # Ejemplo:
        # "example_dataset": DatasetConfig(
        #     name="example_dataset",
        #     task="classification",
        #     target_column="target",
        #     description="Dataset de ejemplo"
        # ),
    }}

    MODELS: Dict[str, ModelConfig] = {{
        # Ejemplo:
        # "example_model": ModelConfig(
        #     name="example_model",
        #     model_type="sklearn",
        #     hyperparameters={{}},
        #     description="Modelo de ejemplo"
        # ),
    }}

    TEST_SIZE = 0.2
    RANDOM_STATE = 42

    @classmethod
    def get_dataset(cls, name: str) -> DatasetConfig:
        if name not in cls.DATASETS:
            raise ValueError(f"Dataset '{{name}}' no disponible. Opciones: {{list(cls.DATASETS.keys())}}")
        return cls.DATASETS[name]

    @classmethod
    def get_model(cls, name: str) -> ModelConfig:
        if name not in cls.MODELS:
            raise ValueError(f"Modelo '{{name}}' no disponible. Opciones: {{list(cls.MODELS.keys())}}")
        return cls.MODELS[name]
''',

    "router.py": '''"""FastAPI router para el módulo {module_id}."""
from fastapi import APIRouter, HTTPException, status
from loguru import logger
from .services import {class_name}Service

router = APIRouter(prefix="/{module_id}", tags=["{module_id}: {module_name}"])
service = {class_name}Service()

@router.get("/")
async def root():
    return {{"module": "{module_id}", "name": "{module_name}", "status": "active"}}

# TODO: Agregar endpoints específicos (train, explain, narrate, etc.)
''',

    "pages/dashboard.py": '''"""Página principal del módulo {module_id} en Streamlit."""
import streamlit as st

def render():
    st.title("{module_name}")
    st.markdown("""
    **Descripción:** {description}
    """)
    st.info("🚧 Módulo en desarrollo - Próximamente")
''',

    "README.md": '''# Módulo {module_id}: {module_name}

**Descripción:** {description}

## Estado
🚧 En desarrollo

## Pendientes
- [ ] Implementar lógica de entrenamiento
- [ ] Implementar explicadores
- [ ] Integrar con LLM
- [ ] Crear visualizaciones
''',
}

def create_module(module_id: str, module_name: str, description: str):
    """Genera la estructura completa de un nuevo módulo."""
    if not module_id.startswith("m") or not module_id[1:].isdigit():
        print(f"❌ El ID del módulo debe ser 'm' seguido de un número (ej: m2)")
        sys.exit(1)

    class_name = module_name.replace(" ", "").replace("-", "")
    module_dir = Path("modules") / module_id

    if module_dir.exists():
        print(f"❌ El módulo {module_id} ya existe en {module_dir}")
        sys.exit(1)

    pages_dir = module_dir / "pages"
    module_dir.mkdir(parents=True)
    pages_dir.mkdir()

    print(f"📁 Creando módulo {module_id} en {module_dir}...")

    for filename, template in TEMPLATES.items():
        if filename.startswith("pages/"):
            filepath = pages_dir / filename.replace("pages/", "")
        else:
            filepath = module_dir / filename
        content = template.format(
            module_id=module_id,
            module_name=module_name,
            description=description,
            class_name=class_name,
        )
        filepath.write_text(content, encoding="utf-8")
        print(f"  ✅ {filepath}")

    # Actualizar __init__.py principal de modules
    init_path = Path("modules") / "__init__.py"
    if init_path.exists():
        content = init_path.read_text(encoding="utf-8")
        if f"# {module_id}" not in content:
            with open(init_path, "a", encoding="utf-8") as f:
                f.write(f"\n# {module_id}: {module_name} (generado automáticamente)")
    else:
        init_path.write_text(f"# Módulos del portafolio XAI\n# {module_id}: {module_name}\n", encoding="utf-8")

    print(f"\n✅ Módulo {module_id} creado exitosamente!")
    print(f"\n📋 Próximos pasos:")
    print(f"   1. Edita {module_dir}/config.py para agregar datasets y modelos")
    print(f"   2. Implementa la lógica en {module_dir}/services.py")
    print(f"   3. Agrega endpoints en {module_dir}/router.py")
    print(f"   4. Registra el módulo en frontend/app.py (ya debería detectarse automáticamente)")

def main():
    parser = argparse.ArgumentParser(description="Genera un nuevo módulo para el portafolio XAI")
    parser.add_argument("--id", required=True, help="ID del módulo (ej: m2)")
    parser.add_argument("--name", required=True, help="Nombre del módulo (ej: 'XAI Vision')")
    parser.add_argument("--description", default="Módulo de explicabilidad", help="Descripción breve")
    args = parser.parse_args()

    create_module(args.id, args.name, args.description)

if __name__ == "__main__":
    main()