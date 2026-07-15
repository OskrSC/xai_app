"""M1 Train page - model training interface."""
import streamlit as st
import pandas as pd
from modules.m1.config import M1Config
from modules.m1.datasets import DatasetLoader
from modules.m1.models import ModelTrainer
from frontend.state import StateManager

def render():
    st.title("🏋️ Entrenar Modelos")
    st.markdown("Entrena modelos ML en los datasets disponibles y revisa sus metricas.")

    with st.sidebar:
        st.header("⚙️ Configuracion")
        dataset_name = st.selectbox(
            "📚 Dataset",
            options=list(M1Config.DATASETS.keys()),
            key="m1_train_dataset",
        )
        model_name = st.selectbox(
            "🤖 Modelo",
            options=list(M1Config.MODELS.keys()),
            key="m1_train_model",
        )
        test_size = st.slider(
            "Test size",
            min_value=0.1, max_value=0.5, value=0.2, step=0.05,
            key="m1_train_test_size",
        )
        train_button = st.button(
            "🚀 Entrenar Modelo",
            type="primary",
            use_container_width=True,
        )

    dataset_cfg = M1Config.get_dataset(dataset_name)
    model_cfg = M1Config.get_model(model_name)

    st.info(f"**Dataset:** {dataset_cfg.description} | **Modelo:** {model_cfg.description}")

    with st.expander("👁️ Preview del Dataset"):
        X, y, metadata = DatasetLoader.load(dataset_name)
        df_preview = X.head(10).copy()
        df_preview["TARGET"] = y.head(10).values
        st.dataframe(df_preview, use_container_width=True)
        st.caption(f"Dataset completo: {X.shape[0]} filas x {X.shape[1]} features")

    result = None
    if train_button:
        with st.spinner(f"Entrenando {model_name} en {dataset_name}..."):
            try:
                data = DatasetLoader.preprocess(
                    X, y,
                    categorical_features=dataset_cfg.categorical_features,
                    test_size=test_size,
                )
                trainer = ModelTrainer()
                result = trainer.train(
                    model_name=model_name,
                    task=dataset_cfg.task,
                    X_train=data["X_train"].values,
                    y_train=data["y_train"],
                    X_test=data["X_test"].values,
                    y_test=data["y_test"],
                    feature_names=data["feature_names"],
                )
                st.success("✅ Modelo entrenado exitosamente!")

                st.session_state["m1_last_result"] = {
                    "dataset_name": dataset_name,
                    "model_name": model_name,
                    "model": result["model"],
                    "metrics": result["metrics"],
                    "data": data,
                    "metadata": metadata,
                }

                st.subheader("📊 Metricas")
                metrics_df = pd.DataFrame([
                    {"Metrica": k, "Valor": f"{v:.4f}"} for k, v in result["metrics"].items()
                ])
                st.dataframe(metrics_df, use_container_width=True, hide_index=True)

                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Train samples", data["X_train"].shape[0])
                with col2:
                    st.metric("Test samples", data["X_test"].shape[0])
                with col3:
                    st.metric("Features", data["X_test"].shape[1])

            except Exception as e:
                st.error(f"❌ Error durante el entrenamiento: {e}")
                result = None

    if result is not None:
        st.markdown("---")
        st.subheader("➡️ Proximos Pasos")
        col1, col2 = st.columns(2)
        with col1:
            if st.button("🔬 Ir a Explicaciones", use_container_width=True, key="goto_explain_btn"):
                StateManager.set("m1_page", "explain")
                StateManager.set("m1_explain_dataset", dataset_name)
                StateManager.set("m1_explain_model", model_name)
                st.rerun()
        with col2:
            if st.button("📝 Ir a Narrativas", use_container_width=True, key="goto_narrate_btn"):
                StateManager.set("m1_page", "narrate")
                StateManager.set("m1_narrate_dataset", dataset_name)
                StateManager.set("m1_narrate_model", model_name)
                st.rerun()