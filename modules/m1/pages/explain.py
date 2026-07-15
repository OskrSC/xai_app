"""M1 Explain page - visualization of explanations."""
import streamlit as st
import numpy as np
from frontend.state import StateManager
from modules.m1.services import M1Service
from modules.m1.visualizations import M1Visualizer
from modules.m1.explainers import ExplainerFactory
from modules.m1.export import to_csv, to_pdf


def _safe_sort_features(local_explanation: dict, n: int = 10) -> list:
    """Sort features safely, handling any value type."""
    items = []
    for k, v in local_explanation.items():
        try:
            # Intentar convertir a float
            if isinstance(v, (list, np.ndarray)):
                # Si es lista/array, tomar el primer elemento o el max
                v = float(np.asarray(v).flatten()[0]) if len(np.asarray(v).flatten()) > 0 else 0.0
            else:
                v = float(v)
            items.append((k, v))
        except (TypeError, ValueError, IndexError):
            continue
    
    return sorted(items, key=lambda x: abs(x[1]), reverse=True)[:n]


def render():
    """Render M1 explain page."""
    st.title("🔬 Explicaciones XAI")
    st.markdown("Genera explicaciones SHAP, LIME y ELI5 para tus modelos entrenados.")

    with st.sidebar:
        st.header("⚙️ Configuracion")
        dataset_name = st.selectbox(
            "📚 Dataset",
            options=["breast_cancer", "adult_income", "california_housing"],
            key="m1_explain_dataset",
        )
        model_name = st.selectbox(
            "🤖 Modelo",
            options=["xgboost", "random_forest", "logistic_regression"],
            key="m1_explain_model",
        )

        availability = ExplainerFactory.available_methods()
        available_methods = [m for m, a in availability.items() if a]

        selected_methods = st.multiselect(
            "🔍 Metodos de explicacion",
            options=available_methods,
            default=["shap"] if "shap" in available_methods else available_methods[:1],
            key="m1_explain_methods",
        )

        explain_button = st.button(
            "🔬 Generar Explicaciones",
            type="primary",
            use_container_width=True,
        )

    if not selected_methods:
        st.warning("Selecciona al menos un metodo de explicacion.")
        return

    if explain_button:
        with st.spinner("Generando explicaciones..."):
            try:
                service = M1Service()
                result = service.run_full_pipeline(
                    dataset_name=dataset_name,
                    model_name=model_name,
                    explainer_methods=selected_methods,
                )

                st.session_state["m1_explain_result"] = result
                st.success("✅ Explicaciones generadas!")

            except Exception as e:
                st.error(f"❌ Error: {e}")
                import traceback
                with st.expander("Ver detalles del error"):
                    st.code(traceback.format_exc())
                return

    # Display results
    if "m1_explain_result" not in st.session_state:
        st.info("👈 Configura los parametros y presiona 'Generar Explicaciones'")
        return

    result = st.session_state["m1_explain_result"]

    # Metrics overview
    st.subheader("📊 Metricas del Modelo")
    metrics = result["model"]["metrics"]
    cols = st.columns(min(len(metrics), 5))
    for i, (metric_name, value) in enumerate(metrics.items()):
        with cols[i % len(cols)]:
            try:
                st.metric(metric_name.replace("_", " ").title(), f"{float(value):.4f}")
            except (TypeError, ValueError):
                st.metric(metric_name.replace("_", " ").title(), str(value))

    st.markdown("---")

    # Tabbed view for each method
    tabs = st.tabs([f"{m.upper()}" for m in result["explanations"].keys()])

    for tab, (method, exps) in zip(tabs, result["explanations"].items()):
        with tab:
            if "error" in exps:
                st.error(f"Error en {method.upper()}: {exps['error']}")
                continue

            st.markdown(f"**Metodo usado:** `{exps['method_used']}`")

            # Global explanation
            st.markdown("### 🌍 Explicacion Global")
            try:
                global_exp = exps["global"]
                
                # Validar que feature_importances sea un dict valido
                if global_exp.feature_importances:
                    # Filtrar valores invalidos
                    valid_imps = {}
                    for k, v in global_exp.feature_importances.items():
                        try:
                            valid_imps[k] = float(v)
                        except (TypeError, ValueError):
                            continue
                    
                    if valid_imps:
                        # Crear un Explanation temporal con valores limpios
                        from modules.m1.explainers import Explanation
                        clean_exp = Explanation(
                            method=global_exp.method,
                            explanation_type="global",
                            feature_names=list(valid_imps.keys()),
                            feature_importances=valid_imps,
                            model_name=global_exp.model_name,
                            task=global_exp.task,
                        )
                        fig = M1Visualizer.feature_importance_bar(clean_exp, n_features=15)
                        st.plotly_chart(fig, use_container_width=True)
                    else:
                        st.warning("No hay importancias validas para mostrar.")
                else:
                    st.warning("No hay importancias de features disponibles.")

                with st.expander("📋 Ver todas las importancias"):
                    importances_df = sorted(
                        [(k, float(v)) for k, v in global_exp.feature_importances.items()],
                        key=lambda x: x[1],
                        reverse=True,
                    )
                    st.dataframe(
                        [{"Feature": f, "Importance": f"{v:.4f}"} for f, v in importances_df],
                        use_container_width=True,
                        hide_index=True,
                    )
            except Exception as e:
                st.warning(f"No se pudo generar visualizacion global: {e}")
                import traceback
                with st.expander("Ver detalles"):
                    st.code(traceback.format_exc())

            st.markdown("---")

            # Local explanations
            st.markdown("### 🎯 Explicaciones Locales")
            local_exps = exps.get("local", [])
            if local_exps and isinstance(local_exps[0], str):
                st.error("Error: las explicaciones locales no tienen el formato correcto.")
                continue

            # Instance selector
            instance_idx = st.selectbox(
                "Seleccionar instancia",
                options=range(len(local_exps)),
                format_func=lambda x: f"Instancia #{local_exps[x].instance_index}",
                key=f"m1_local_{method}",
            )

            local_exp = local_exps[instance_idx]

            # Prediction info
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("🎯 Prediccion", local_exp.prediction)
            with col2:
                try:
                    conf_str = f"{local_exp.confidence:.1%}" if local_exp.confidence else "N/A"
                except (TypeError, ValueError):
                    conf_str = str(local_exp.confidence) if local_exp.confidence else "N/A"
                st.metric("🎲 Confianza", conf_str)
            with col3:
                try:
                    base_str = f"{local_exp.base_value:.4f}" if local_exp.base_value else "N/A"
                except (TypeError, ValueError):
                    base_str = str(local_exp.base_value) if local_exp.base_value else "N/A"
                st.metric("📍 Valor Base", base_str)

            # Waterfall plot
            try:
                # Validar que local_explanation sea un dict valido
                if local_exp.local_explanation:
                    # Limpiar valores
                    clean_local = {}
                    for k, v in local_exp.local_explanation.items():
                        try:
                            if isinstance(v, (list, np.ndarray)):
                                v = float(np.asarray(v).flatten()[0])
                            else:
                                v = float(v)
                            clean_local[k] = v
                        except (TypeError, ValueError, IndexError):
                            continue
                    
                    if clean_local:
                        from modules.m1.explainers import Explanation
                        clean_exp = Explanation(
                            method=local_exp.method,
                            explanation_type="local",
                            feature_names=list(clean_local.keys()),
                            local_explanation=clean_local,
                            model_name=local_exp.model_name,
                            task=local_exp.task,
                            instance_index=local_exp.instance_index,
                            prediction=local_exp.prediction,
                            confidence=local_exp.confidence,
                            base_value=local_exp.base_value,
                        )
                        fig = M1Visualizer.local_explanation_waterfall(clean_exp, n_features=10)
                        st.plotly_chart(fig, use_container_width=True)
                    else:
                        st.warning("No hay contribuciones locales validas.")
                else:
                    st.warning("No hay explicacion local disponible.")
            except Exception as e:
                st.warning(f"No se pudo generar waterfall: {e}")
                # Fallback to table
                if local_exp.local_explanation:
                    sorted_local = _safe_sort_features(local_exp.local_explanation, n=10)
                    st.dataframe(
                        [{"Feature": f, "Contribucion": f"{v:+.4f}"} for f, v in sorted_local],
                        use_container_width=True,
                        hide_index=True,
                    )

    # Method comparison
    valid_methods = [m for m, e in result["explanations"].items() if "error" not in e]
    if len(valid_methods) >= 2:
        st.markdown("---")
        st.subheader("📊 Comparacion de Metodos")
        try:
            method_imps = {}
            for m in valid_methods:
                exp_data = result["explanations"][m]["global"]
                if exp_data.feature_importances:
                    # Limpiar valores
                    clean = {}
                    for k, v in exp_data.feature_importances.items():
                        try:
                            clean[k] = float(v)
                        except (TypeError, ValueError):
                            continue
                    if clean:
                        method_imps[m] = clean
            
            if len(method_imps) >= 2:
                fig = M1Visualizer.method_comparison_radar(method_imps, top_n=8)
                st.plotly_chart(fig, use_container_width=True)
        except Exception as e:
            st.warning(f"No se pudo generar comparacion: {e}")

    # Next steps
    st.markdown("---")
    if st.button("📝 Generar Narrativas LLM", use_container_width=True, type="primary", key="goto_narrate_from_explain"):
        dataset_name = st.session_state.get("m1_explain_dataset", "breast_cancer")
        model_name = st.session_state.get("m1_explain_model", "xgboost")
        StateManager.set("m1_page", "narrate")
        StateManager.set("m1_narrate_dataset", dataset_name)
        StateManager.set("m1_narrate_model", model_name)
        st.rerun()
        
# Botones de descarga
if st.button("📥 Descargar CSV"):
    csv_data = to_csv(result["explanations"], include_narratives=False)
    st.download_button(
        label="⬇️ Descargar CSV",
        data=csv_data,
        file_name="explicaciones.csv",
        mime="text/csv",
    )

if st.button("📄 Descargar PDF"):
    pdf_buffer = to_pdf(result["explanations"])
    st.download_button(
        label="⬇️ Descargar PDF",
        data=pdf_buffer,
        file_name="explicaciones.pdf",
        mime="application/pdf",
    )