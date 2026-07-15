"""FastAPI con documentaci車n enriquecida."""
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.openapi.utils import get_openapi
from loguru import logger
import sys
from core.llm_gateway import get_llm_gateway
from core.registry import ModuleRegistry

logger.remove()
logger.add(sys.stderr, format="<green>{time}</green> | <level>{level}</level> | {message}")

app = FastAPI(
    title="XAI Portfolio API",
    version="0.1.0",
    description="API modular para explicabilidad de modelos de machine learning.",
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

# Cargar m車dulos
import modules

# Incluir routers
for module_id, module_class in ModuleRegistry._modules.items():
    try:
        router_module = __import__(f"modules.{module_id}.router", fromlist=["router"])
        router = getattr(router_module, "router", None)
        if router:
            app.include_router(router)
            logger.info(f"? Router de {module_id} incluido")
    except ImportError as e:
        logger.warning(f"No se pudo importar router para {module_id}: {e}")

@app.get("/")
async def root():
    return {
        "message": "XAI Portfolio API",
        "version": "app.version",
        "modules": list(ModuleRegistry.list_modules().keys()),
        "docs": "/docs",
    }

@app.get("/health")
async def health():
    gateway = get_llm_gateway()
    return {
        "status": "healthy",
        "llm_providers": gateway.get_available_providers(),
        "modules": list(ModuleRegistry.list_modules().keys()),
    }

@app.get("/llm/status")
async def llm_status():
    gateway = get_llm_gateway()
    providers = gateway.get_available_providers()
    status = {}
    for provider in providers:
        try:
            gateway.complete("Test", max_tokens=5, provider=provider, use_cache=False)
            status[provider] = "healthy"
        except Exception as e:
            status[provider] = f"unhealthy: {str(e)[:50]}"
    return {"providers": status}

# Personalizar OpenAPI con ejemplos
def custom_openapi():
    if app.openapi_schema:
        return app.openapi_schema
    openapi_schema = get_openapi(
        title="XAI Portfolio API",
        version="0.1.0",
        description=(
            "API para el portafolio de ciencia de datos XAI.\n\n"
            "### M車dulos disponibles\n"
            f"{chr(10).join(['- ' + mid + ': ' + name for mid, name in ModuleRegistry.list_modules().items()])}\n\n"
            "### Autenticaci車n\n"
            "No se requiere autenticaci車n (modo desarrollo).\n\n"
            "### Ejemplo de uso\n"
            "```bash\n"
            "curl -X POST http://localhost:8000/m1/train \\\n"
            "  -H 'Content-Type: application/json' \\\n"
            "  -d '{\"dataset_name\": \"breast_cancer\", \"model_name\": \"xgboost\"}'\n"
            "```"
        ),
        routes=app.routes,
    )
    app.openapi_schema = openapi_schema
    return app.openapi_schema

app.openapi = custom_openapi