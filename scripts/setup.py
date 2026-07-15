"""Setup script for XAI Portfolio App."""
import os
from pathlib import Path
from loguru import logger


def setup_directories():
    dirs = ["data/raw", "data/processed", "data/models", "data/mlartifacts", "reports", "logs"]
    for d in dirs:
        Path(d).mkdir(parents=True, exist_ok=True)
        gitkeep = Path(d) / ".gitkeep"
        if not gitkeep.exists():
            gitkeep.touch()
    logger.info("Directories created")


def setup_env():
    env_file = Path(".env")
    env_example = Path(".env.example")
    if not env_file.exists() and env_example.exists():
        import shutil
        shutil.copy(env_example, env_file)
        logger.warning(".env created from .env.example. Please add your API keys!")


def setup_database():
    try:
        from core.database import get_database
        get_database()
        logger.info("Database initialized")
    except Exception as e:
        logger.error(f"Database init failed: {e}")


def check_api_keys():
    keys = ["OPENROUTER_API_KEY", "GROQ_API_KEY", "GOOGLE_API_KEY"]
    configured = [k for k in keys if os.getenv(k)]
    if configured:
        logger.info(f"API keys configured: {configured}")
    else:
        logger.warning("No API keys configured! Set at least one.")


def main():
    logger.info("Setting up XAI Portfolio App...")
    setup_directories()
    setup_env()
    setup_database()
    check_api_keys()
    logger.info("Setup complete!")


if __name__ == "__main__":
    main()
