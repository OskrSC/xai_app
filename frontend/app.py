"""Dashboard global con StateManager."""
import streamlit as st
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from frontend.state import StateManager
from core.registry import ModuleRegistry

import modules

st.set_page_config(page_title="XAI Portfolio App", page_icon="🎯", layout="wide")
StateManager.init()

registered_modules = ModuleRegistry.list_modules()
module_options = {"home": ("🏠 Home", "Dashboard principal")}
for mid, name in registered_modules.items():
    module_options[mid] = (f"📊 {name}", f"Modulo {mid}")

st.sidebar.title("🎯 XAI Portfolio")
st.sidebar.markdown("---")
st.sidebar.markdown("### 📦 Modulos")

selected = st.sidebar.radio(
    "Seleccionar Modulo",
    options=list(module_options.keys()),
    format_func=lambda x: module_options[x][0],
    key="main_module_radio",
)

if selected == "home":
    st.title("🎯 XAI Portfolio App")
    st.markdown("### Aplicativo modular de portafolio de Ciencia de Datos")
    st.markdown("---")
    st.markdown("## 📚 Modulos Disponibles")
    cols = st.columns(3)
    for i, (mid, (name, desc)) in enumerate(module_options.items()):
        if mid == "home":
            continue
        with cols[i % 3]:
            st.markdown(f"### {name}")
            st.caption(desc)
            status = "✅ Activo" if mid in registered_modules else "🚧 En desarrollo"
            st.markdown(f"**Estado:** {status}")
            st.markdown("---")

elif selected in ModuleRegistry._modules:
    module_id = selected
    with st.sidebar:
        st.markdown(f"### 🔧 {module_id.upper()} Navegacion")
        if module_id == "m1":
            def _sync_radio_to_page():
                StateManager.set("m1_page", st.session_state["m1_page_radio"])
            m1_pages = {
                "home": "🏠 Overview",
                "train": "🏋️ Entrenar",
                "explain": "🔬 Explicar",
                "narrate": "📝 Narrar"
            }
            st.radio(
                "Pagina",
                options=list(m1_pages.keys()),
                format_func=lambda x: m1_pages[x],
                key="m1_page_radio",
                on_change=_sync_radio_to_page,
            )
        else:
            st.info("Paginas personalizadas proximamente")

    if module_id == "m1":
        page = StateManager.get("m1_page", "home")
        if page == "home":
            from modules.m1.pages import dashboard
            dashboard.render()
        elif page == "train":
            from modules.m1.pages import train
            train.render()
        elif page == "explain":
            from modules.m1.pages import explain
            explain.render()
        elif page == "narrate":
            from modules.m1.pages import narrate
            narrate.render()
    else:
        st.title(f"Modulo {module_id}")
        try:
            mod = ModuleRegistry.instantiate(module_id)
            st.write(f"**Nombre:** {mod.module_name}")
            st.write(f"**Datasets disponibles:** {mod.get_available_datasets()}")
            st.write(f"**Modelos disponibles:** {mod.get_available_models()}")
        except Exception as e:
            st.error(f"Error al instanciar modulo: {e}")
else:
    st.error("Modulo no reconocido")