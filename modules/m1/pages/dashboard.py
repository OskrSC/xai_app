"""M1 Home page - module overview."""
import streamlit as st
from modules.m1.config import M1Config
from modules.m1.explainers import ExplainerFactory
from frontend.state import StateManager

def render():
    st.title("📊 M1: XAI Business")
    st.markdown(
        """
        **Explicabilidad para modelos tabulares** usando SHAP, LIME y ELI5,
        con narrativas en lenguaje natural generadas por LLM.
        """
    )
    st.markdown("---")

    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("📚 Datasets", len(M1Config.DATASETS))
        for name, cfg in M1Config.DATASETS.items():
            with st.expander(f"**{name}**"):
                st.caption(cfg.description)
                st.markdown(f"**Task:** `{cfg.task}`")
                if cfg.categorical_features:
                    st.markdown(f"**Categorical:** {len(cfg.categorical_features)} features")
    with col2:
        st.metric("🤖 Modelos", len(M1Config.MODELS))
        for name, cfg in M1Config.MODELS.items():
            with st.expander(f"**{name}**"):
                st.caption(cfg.description)
                st.markdown(f"**Type:** `{cfg.model_type}`")
                st.json(cfg.hyperparameters)
    with col3:
        availability = ExplainerFactory.available_methods()
        st.metric("🔍 Explicadores", sum(availability.values()))
        for method, available in availability.items():
            icon = "✅" if available else "❌"
            st.markdown(f"{icon} **{method.upper()}**")

    st.markdown("---")
    st.subheader("🚀 Acciones Rapidas")
    col1, col2, col3 = st.columns(3)
    with col1:
        if st.button("📋 Ver Datasets", use_container_width=True):
            StateManager.set("m1_page", "train")
            st.rerun()
    with col2:
        if st.button("🔬 Generar Explicaciones", use_container_width=True):
            StateManager.set("m1_page", "explain")
            st.rerun()
    with col3:
        if st.button("📝 Narrativas LLM", use_container_width=True):
            StateManager.set("m1_page", "narrate")
            st.rerun()