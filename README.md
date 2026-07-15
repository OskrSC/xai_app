# XAI Portfolio App

Aplicativo modular de portafolio de Ciencia de Datos con 8 modulos especializados.

## Quick Start

1. `python -m venv venv && source venv/bin/activate`
2. `pip install -e ".[dev]"`
3. `cp .env.example .env` y agregar API keys
4. `python scripts/setup.py`
5. `uvicorn api.main:app --reload`
6. `streamlit run frontend/app.py`

## LLM Providers Gratuitos

- OpenRouter: Llama 3.1 8B, Gemma 2 9B, Mistral 7B
- Groq: Llama 3.3 70B, Mixtral 8x7B
- Google AI Studio: Gemini 2.0 Flash
