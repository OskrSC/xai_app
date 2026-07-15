# Guía de contribución al XAI Portfolio App

Gracias por tu interés en contribuir. Sigue estas pautas para mantener la calidad y coherencia del proyecto.

## Estructura del proyecto

xai-portfolio-app/
├── core/ # Servicios compartidos
│ ├── llm_gateway/
│ ├── services/
│ └── registry.py
├── modules/ # Módulos (m1, m2, ...)
│ ├── m1/
│ └── m2/
├── frontend/ # Streamlit UI
├── api/ # FastAPI
├── tests/ # Tests unitarios e integración
└── scripts/ # Utilidades (generador de módulos)


## Agregar un nuevo módulo
1. Ejecuta el generador:

   python scripts/create_module.py --id mX --name "Nombre" --description "Descripción"
   
2. Implementa la lógica en services.py

3. Agrega datasets y modelos en config.py

4. Registra el módulo (ya se hace automáticamente)

Estándares de código
Python: 3.10+

Linters: Ruff, Black, MyPy (ejecutar pre-commit)

Tests: Pytest con cobertura ≥80%

Flujo de trabajo
Crea una rama: git checkout -b feature/nueva-funcionalidad

Realiza cambios y añade tests

Ejecuta tests: pytest tests/ -v

Ejecuta pre-commit: pre-commit run --all-files

Envía un Pull Request a main

Reportar issues
Usa la plantilla de issues en GitHub:

Bug report: Describe el problema, pasos para reproducirlo y entorno.

Feature request: Explica la funcionalidad deseada y caso de uso.

Estilo de código
Docstrings: Usa Google-style para todas las funciones públicas.

Tipado: Usa type hints en todos los parámetros y retornos.

Logging: Usa loguru con niveles apropiados.

Licencia
MIT – puedes usar, modificar y distribuir libremente.

¡Gracias por contribuir!