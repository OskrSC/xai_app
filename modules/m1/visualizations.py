"""Visualizaciones interactivas con Plotly optimizadas."""
from typing import Dict, List, Optional, Any
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from modules.m1.explainers import Explanation


def _optimize_figure(fig: go.Figure, height: int = 400) -> go.Figure:
    """Aplica optimizaciones de tamaño y estilo a una figura Plotly."""
    fig.update_layout(
        autosize=True,
        margin=dict(l=20, r=20, t=40, b=20),
        font=dict(size=10),
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        height=height,
        hovermode='x unified',
    )
    # Reducir número de ticks para mejorar rendimiento
    fig.update_xaxes(nticks=8, showgrid=True, gridcolor='rgba(200,200,200,0.3)')
    fig.update_yaxes(nticks=10, showgrid=True, gridcolor='rgba(200,200,200,0.3)')
    return fig


class M1Visualizer:
    """Genera gráficos Plotly interactivos optimizados para M1."""

    @staticmethod
    def feature_importance_bar(
        explanation: Explanation,
        n_features: int = 15,
        title: Optional[str] = None,
    ) -> go.Figure:
        """Gráfico de barras de importancia global."""
        if explanation.explanation_type != "global" or not explanation.feature_importances:
            raise ValueError("Requiere explicación global con feature_importances")

        valid_items = []
        for k, v in explanation.feature_importances.items():
            try:
                if isinstance(v, (list, np.ndarray)):
                    v = float(np.asarray(v).flatten()[0])
                else:
                    v = float(v)
                valid_items.append((k, v))
            except (TypeError, ValueError, IndexError):
                continue

        if not valid_items:
            raise ValueError("No hay importancias válidas")

        items = sorted(valid_items, key=lambda x: x[1], reverse=True)[:n_features]
        features = [f[0] for f in items][::-1]
        importances = [f[1] for f in items][::-1]

        fig = go.Figure(go.Bar(
            x=importances,
            y=features,
            orientation='h',
            marker=dict(
                color=importances,
                colorscale='Blues',
                showscale=True,
                colorbar=dict(title="Importancia"),
            ),
            text=[f"{v:.3f}" for v in importances],
            textposition='outside',
            hovertemplate='<b>%{y}</b><br>Importancia: %{x:.4f}<extra></extra>',
        ))

        default_title = (
            f"{explanation.method.upper()} - Importancia Global "
            f"({explanation.model_name})"
        )
        fig.update_layout(
            title=title or default_title,
            xaxis_title="Importancia media",
            yaxis_title="Característica",
            showlegend=False,
        )
        return _optimize_figure(fig, height=max(300, n_features * 25))

    @staticmethod
    def shap_beeswarm(
        explanation: Explanation,
        max_display: int = 20,
        title: Optional[str] = None,
    ) -> go.Figure:
        """Gráfico tipo beeswarm para SHAP (versión simplificada)."""
        if explanation.shap_values is None:
            raise ValueError("SHAP beeswarm requiere shap_values")

        shap_values = explanation.shap_values
        if isinstance(shap_values, list):
            sv = np.mean([np.abs(s) for s in shap_values], axis=0)
        else:
            if hasattr(shap_values, "values"):
                sv = shap_values.values
            else:
                sv = shap_values

        mean_abs = np.mean(np.abs(sv), axis=0)
        indices = np.argsort(mean_abs)[::-1][:max_display]

        features = [explanation.feature_names[i] for i in indices]
        importances = mean_abs[indices]

        fig = go.Figure(go.Bar(
            x=importances[::-1],
            y=features[::-1],
            orientation='h',
            marker_color='rgb(200, 50, 50)',
            text=[f"{v:.3f}" for v in importances[::-1]],
            textposition='outside',
        ))

        default_title = f"SHAP - Importancia media |{explanation.model_name}"
        fig.update_layout(
            title=title or default_title,
            xaxis_title="|SHAP value| medio",
            yaxis_title="Característica",
            showlegend=False,
        )
        return _optimize_figure(fig, height=max(300, max_display * 25))

    @staticmethod
    def local_explanation_waterfall(
        explanation: Explanation,
        n_features: int = 10,
        title: Optional[str] = None,
    ) -> go.Figure:
        """Gráfico waterfall de contribuciones locales."""
        if explanation.explanation_type != "local" or not explanation.local_explanation:
            raise ValueError("Requiere explicación local")

        valid_items = []
        for k, v in explanation.local_explanation.items():
            try:
                if isinstance(v, (list, np.ndarray)):
                    v = float(np.asarray(v).flatten()[0])
                else:
                    v = float(v)
                valid_items.append((k, v))
            except (TypeError, ValueError, IndexError):
                continue

        if not valid_items:
            raise ValueError("No hay contribuciones locales válidas")

        items = sorted(valid_items, key=lambda x: abs(x[1]), reverse=True)[:n_features]
        features = [f[0] for f in items][::-1]
        contributions = [f[1] for f in items][::-1]

        colors = ['rgb(34, 139, 34)' if c > 0 else 'rgb(220, 50, 50)' for c in contributions]

        fig = go.Figure(go.Bar(
            x=contributions,
            y=features,
            orientation='h',
            marker=dict(color=colors),
            text=[f"{c:+.4f}" for c in contributions],
            textposition='outside',
            hovertemplate='<b>%{y}</b><br>Contribución: %{x:+.4f}<extra></extra>',
        ))

        pred_str = (
            f"Pred: {explanation.prediction}"
            + (f", Conf: {explanation.confidence:.1%}" if explanation.confidence else "")
        )
        base_str = f"Base: {explanation.base_value:.4f}" if explanation.base_value else ""

        default_title = (
            f"{explanation.method.upper()} - Explicación Local (Instancia #{explanation.instance_index})<br>"
            f"<sup>{pred_str} | {base_str}</sup>"
        )
        fig.update_layout(
            title=title or default_title,
            xaxis_title="Contribución a la predicción",
            yaxis_title="Característica",
            showlegend=False,
        )
        return _optimize_figure(fig, height=max(300, n_features * 30))

    @staticmethod
    def model_comparison(
        comparisons: Dict[str, Dict[str, float]],
        metric: str = "accuracy",
        title: Optional[str] = None,
    ) -> go.Figure:
        """Compara modelos según una métrica."""
        valid = {
            name: metrics
            for name, metrics in comparisons.items()
            if "error" not in metrics and metric in metrics
        }
        if not valid:
            raise ValueError(f"No hay modelos con la métrica '{metric}'")

        names = list(valid.keys())
        values = [valid[n][metric] for n in names]

        fig = go.Figure(go.Bar(
            x=names,
            y=values,
            marker=dict(
                color=values,
                colorscale='Viridis',
                showscale=True,
                colorbar=dict(title=metric.capitalize()),
            ),
            text=[f"{v:.4f}" for v in values],
            textposition='outside',
        ))

        default_title = f"Comparación de Modelos - {metric.capitalize()}"
        fig.update_layout(
            title=title or default_title,
            xaxis_title="Modelo",
            yaxis_title=metric.capitalize(),
            yaxis=dict(range=[0, max(values) * 1.15]),
            showlegend=False,
        )
        return _optimize_figure(fig, height=350)

    @staticmethod
    def method_comparison_radar(
        method_importances: Dict[str, Dict[str, float]],
        top_n: int = 10,
        title: Optional[str] = None,
    ) -> go.Figure:
        """Radar comparando importancias entre métodos."""
        all_features = set()
        for imps in method_importances.values():
            sorted_feats = sorted(imps.items(), key=lambda x: x[1], reverse=True)[:top_n]
            all_features.update([f[0] for f in sorted_feats])

        features = list(all_features)[:top_n]
        if not features:
            raise ValueError("No hay features para comparar")

        fig = go.Figure()
        for method, imps in method_importances.items():
            values = [imps.get(f, 0) for f in features] + [imps.get(features[0], 0)]
            fig.add_trace(go.Scatterpolar(
                r=values,
                theta=features + [features[0]],
                fill='toself',
                name=method.upper(),
                opacity=0.6,
                line=dict(width=1.5),
            ))

        fig.update_layout(
            polar=dict(
                radialaxis=dict(visible=True, range=[0, None]),
                angularaxis=dict(tickfont=dict(size=9)),
            ),
            title=title or "Comparación de Métodos - Radar",
            showlegend=True,
        )
        return _optimize_figure(fig, height=450)