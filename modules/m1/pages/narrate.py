"""M1 Narrate page - LLM narrative generation and display."""
import streamlit as st
import json

from modules.m1.services import M1Service
from modules.m1.explainers import ExplainerFactory
from frontend.state import StateManager


def render():
    """Render M1 narrate page."""
    st.title("📝 Narrativas LLM")
    st.markdown("Genera narrativas en lenguaje natural para explicaciones XAI usando LLMs.")

    # Sidebar configuration
    with st.sidebar:
        st.header("⚙️ Configuración")
        dataset_name = st.selectbox(
            "📚 Dataset",
            options=["breast_cancer", "adult_income", "california_housing"],
            index=["breast_cancer", "adult_income", "california_housing"].index(
                st.session_state.get("m1_narrate_dataset", "breast_cancer")
            ),
            key="m1_narrate_dataset",
        )
        model_name = st.selectbox(
            "🤖 Modelo",
            options=["xgboost", "random_forest", "logistic_regression"],
            index=["xgboost", "random_forest", "logistic_regression"].index(
                st.session_state.get("m1_narrate_model", "xgboost")
            ),
            key="m1_narrate_model",
        )
        level = st.radio(
            "🎚️ Nivel de detalle",
            options=["executive", "technical", "full"],
            format_func=lambda x: {
                "executive": "📊 Ejecutivo (stakeholders)",
                "technical": "🔬 Técnico (data scientists)",
                "full": "📖 Completo",
            }[x],
            key="m1_narrate_level",
            horizontal=False,
        )

        availability = ExplainerFactory.available_methods()
        available_methods = [m for m, a in availability.items() if a]

        selected_methods = st.multiselect(
            "🔍 Métodos a narrar",
            options=available_methods,
            default=["shap"] if "shap" in available_methods else available_methods[:1],
            key="m1_narrate_methods",
        )

        narrate_button = st.button(
            "✨ Generar Narrativas",
            type="primary",
            use_container_width=True,
        )

    if not selected_methods:
        st.warning("Selecciona al menos un método.")
        return

    # Generate narratives when button is clicked
    if narrate_button:
        with st.spinner("Generando narrativas con LLM (puede tomar unos segundos)..."):
            try:
                service = M1Service()
                result = service.narrate_explanations(
                    dataset_name=dataset_name,
                    model_name=model_name,
                    level=level,
                )
                # Store result in session state
                st.session_state["m1_narrate_result"] = result
                st.success("✅ Narrativas generadas!")
            except Exception as e:
                st.error(f"❌ Error: {e}")
                import traceback
                with st.expander("Ver detalles del error"):
                    st.code(traceback.format_exc())
                return

    # Display existing result if available
    if "m1_narrate_result" not in st.session_state:
        st.info("👈 Configura los parámetros y presiona 'Generar Narrativas'")
        return

    result = st.session_state["m1_narrate_result"]
    narrations = result.get("narrations", {})

    # Stats
    stats = result.get("narrator_stats", {})
    st.markdown("### 📊 Estadísticas del Narrador")
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("LLM Calls", stats.get("misses", 0))
    with col2:
        st.metric("Fallbacks", stats.get("fallbacks", 0))
    with col3:
        cache = stats.get("llm_cache_stats", {})
        st.metric("Cache Entries", cache.get("total_entries", 0))
    with col4:
        st.metric("Cache Hits", cache.get("total_hits", 0))

    st.markdown("---")

    # If no narrations, show message
    if not narrations:
        st.warning("No se generaron narrativas. Verifica que los métodos seleccionados estén disponibles.")
        return

    # Create tabs for each method (excluding comparison)
    method_keys = [m for m in narrations.keys() if m != "_comparison"]
    if not method_keys:
        st.warning("No hay métodos con narrativas para mostrar.")
        return

    tabs = st.tabs([f"{m.upper()}" for m in method_keys])

    for tab, method in zip(tabs, method_keys):
        with tab:
            narration_data = narrations[method]

            if "error" in narration_data:
                st.error(f"Error: {narration_data['error']}")
                continue

            # Global narration
            if "global" in narration_data:
                st.markdown("### 🌍 Narrativa Global")
                _render_narration(narration_data["global"], level)

            st.markdown("---")

            # Local narrations
            if "local" in narration_data and narration_data["local"]:
                st.markdown("### 🎯 Narrativas Locales")
                local_narrations = narration_data["local"]

                # Selector for local instance
                instance_idx = st.selectbox(
                    "Seleccionar instancia",
                    options=range(len(local_narrations)),
                    format_func=lambda x: f"Instancia #{x}",
                    key=f"m1_narrate_local_{method}",
                )
                if instance_idx < len(local_narrations):
                    _render_narration(local_narrations[instance_idx], level, is_local=True)

    # Comparison section
    if "_comparison" in narrations:
        st.markdown("---")
        st.markdown("### 🔀 Comparación Entre Métodos")
        comparison = narrations["_comparison"]

        if "executive_summary" in comparison:
            st.info(f"**Resumen Ejecutivo:** {comparison['executive_summary']}")

        if "consensus_features" in comparison:
            st.markdown("**🤝 Features de Consenso:**")
            for f in comparison["consensus_features"]:
                st.markdown(f"  • {f}")

        if "recommended_method" in comparison:
            st.success(f"**Método Recomendado:** {comparison['recommended_method']}")

        if "technical_notes" in comparison:
            with st.expander("📖 Notas Técnicas"):
                st.markdown(comparison["technical_notes"])

    # Export buttons
    st.markdown("---")
    st.markdown("### 💾 Exportar Resultados")
    col1, col2 = st.columns(2)
    with col1:
        if st.button("📄 Descargar JSON", use_container_width=True):
            json_str = json.dumps(narrations, indent=2, default=str)
            st.download_button(
                label="⬇️ Descargar",
                data=json_str,
                file_name=f"m1_narrations_{dataset_name}_{model_name}.json",
                mime="application/json",
                key="download_json"
            )

    # Button to go back to explain page
    st.markdown("---")
    if st.button("🔬 Volver a Explicaciones", use_container_width=True, key="back_to_explain"):
        StateManager.set("m1_page", "explain")
        st.rerun()


def _render_narration(narration: dict, level: str, is_local: bool = False):
    """Helper to render a narration dict with Streamlit components."""
    metadata = narration.get("metadata", {})
    fallback = narration.get("_fallback_used", False)

    if fallback:
        st.warning("⚠️ Narrativa generada con fallback estático (LLM no disponible)")
    else:
        st.success(f"✅ Narrativa generada por LLM ({metadata.get('method', '').upper()})")

    if not is_local:
        if "executive_summary" in narration:
            st.info(f"**📊 Resumen Ejecutivo:**\n\n{narration['executive_summary']}")

        if "technical_explanation" in narration:
            with st.expander("🔬 Explicación Técnica"):
                st.markdown(narration["technical_explanation"])

        if "key_insights" in narration:
            st.markdown("**💡 Key Insights:**")
            for insight in narration["key_insights"]:
                st.markdown(f"  • {insight}")

        if "driving_factors" in narration:
            st.markdown("**🎯 Factores Principales:**")
            for i, factor in enumerate(narration["driving_factors"], 1):
                st.markdown(f"  {i}. {factor}")

        if "caveats" in narration:
            with st.expander("⚠️ Caveats y Limitaciones"):
                for caveat in narration["caveats"]:
                    st.markdown(f"  • {caveat}")

        if "recommendations" in narration:
            with st.expander("📋 Recomendaciones"):
                for rec in narration["recommendations"]:
                    st.markdown(f"  • {rec}")

        if "confidence_assessment" in narration:
            st.markdown(f"**🎲 Evaluación de Confianza:** {narration['confidence_assessment']}")
    else:
        if "executive_summary" in narration:
            st.info(f"**📊 Resumen:**\n\n{narration['executive_summary']}")

        if "key_insights" in narration:
            st.markdown("**💡 Key Insights:**")
            for insight in narration["key_insights"]:
                st.markdown(f"  • {insight}")

        if "driving_factors" in narration:
            st.markdown("**🎯 Factores Principales:**")
            for i, factor in enumerate(narration["driving_factors"], 1):
                st.markdown(f"  {i}. {factor}")

        if "confidence_assessment" in narration:
            st.markdown(f"**🎲 Confianza:** {narration['confidence_assessment']}")