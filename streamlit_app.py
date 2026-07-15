# streamlit_app.py
"""Punto de entrada para despliegues en la nube."""
import sys
from pathlib import Path

# Agregar el directorio actual al path
sys.path.insert(0, str(Path(__file__).parent))

# Ejecutar la aplicación principal de Streamlit
if __name__ == "__main__":
    import streamlit.web.cli as stcli
    import os
    
    # Forzar la ejecución de frontend/app.py
    args = ["streamlit", "run", "frontend/app.py", 
            "--server.port", os.getenv("PORT", "8501"),
            "--server.address", "0.0.0.0",
            "--server.headless", "true"]
    sys.argv = args
    sys.exit(stcli.main())