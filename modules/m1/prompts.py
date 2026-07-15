"""Templates de prompts para generación de narrativas XAI."""
from typing import Dict, List, Optional
from dataclasses import dataclass


@dataclass
class PromptContext:
    """Contexto enriquecido para el prompt."""
    dataset_name: str
    dataset_description: str
    model_name: str
    model_type: str
    task: str
    metrics: Dict[str, float]
    method: str
    explanation_type: str  # "global" o "local"
    top_features: List[tuple]  # [(name, importance), ...]
    feature_names: List[str]
    # Solo para local
    prediction: Optional[str] = None
    confidence: Optional[float] = None
    instance_index: Optional[int] = None
    base_value: Optional[float] = None


class PromptTemplates:
    """Colección de templates de prompts para XAI."""

    SYSTEM_PROMPT = """Eres un experto en IA Explicable (XAI) con experiencia comunicando 
resultados técnicos a audiencias diversas. Tu rol es transformar análisis técnicos de 
modelos de machine learning en narrativas claras, precisas y accionables.

Principios:
- Sé preciso con los datos técnicos
- Usa lenguaje accesible pero profesional
- Destaca insights accionables
- Sé honesto sobre limitaciones
- Evita jerga innecesaria"""

    @staticmethod
    def global_explanation(context: PromptContext) -> str:
        """Prompt para explicación global."""
        metrics_str = ", ".join([f"{k}: {v:.3f}" for k, v in context.metrics.items()])
        features_str = "\n".join([
            f"  - {name}: {imp:.4f}" for name, imp in context.top_features[:10]
        ])
        
        return f"""## Contexto del Análisis
- **Dataset**: {context.dataset_name} ({context.dataset_description})
- **Modelo**: {context.model_name} ({context.model_type})
- **Tarea**: {context.task}
- **Métricas**: {metrics_str}
- **Método de explicación**: {context.method.upper()}
- **Tipo de explicación**: Global (importancia general de features)

## Resultados Técnicos
Top 10 features más importantes:
{features_str}

## Tu Tarea
Genera una narrativa estructurada en formato JSON con las siguientes claves:

1. **executive_summary** (string, 2-3 oraciones): Resumen para ejecutivos/stakeholders no técnicos. 
   Enfócate en QUÉ features importan más y POR QUÉ esto es relevante para el negocio.

2. **technical_explanation** (string, 1 párrafo detallado): Explicación técnica para data scientists. 
   Describe el método {context.method.upper()}, cómo interpretar los valores, y patrones observados.

3. **key_insights** (array de 3-5 strings): Insights accionables en bullet points. 
   Cada insight debe ser específico y basado en los datos.

4. **caveats** (array de 2-3 strings): Limitaciones, advertencias o consideraciones importantes. 
   Incluye aspectos como correlación vs causalidad, dependencia del dataset, etc.

5. **recommendations** (array de 2-3 strings): Recomendaciones accionables basadas en el análisis.

Responde SOLO con JSON válido, sin texto adicional antes o después."""

    @staticmethod
    def local_explanation(context: PromptContext) -> str:
        """Prompt para explicación local (instancia específica)."""
        metrics_str = ", ".join([f"{k}: {v:.3f}" for k, v in context.metrics.items()])
        features_str = "\n".join([
            f"  - {name}: {imp:+.4f} {'(↑ empuja hacia clase positiva)' if imp > 0 else '(↓ empuja hacia clase negativa)'}"
            for name, imp in context.top_features[:10]
        ])
        
        confidence_str = f"{context.confidence:.1%}" if context.confidence else "N/A"
        base_str = f"{context.base_value:.4f}" if context.base_value else "N/A"
        
        return f"""## Contexto del Análisis
- **Dataset**: {context.dataset_name} ({context.dataset_description})
- **Modelo**: {context.model_name} ({context.model_type})
- **Tarea**: {context.task}
- **Métricas del modelo**: {metrics_str}
- **Método de explicación**: {context.method.upper()}
- **Tipo de explicación**: Local (instancia específica #{context.instance_index})

## Predicción de la Instancia
- **Predicción**: {context.prediction}
- **Confianza**: {confidence_str}
- **Valor base (esperado)**: {base_str}

## Contribuciones de Features (Top 10)
{features_str}

## Tu Tarea
Genera una narrativa estructurada en formato JSON con las siguientes claves:

1. **executive_summary** (string, 2-3 oraciones): Explica POR QUÉ el modelo hizo esta predicción 
   específica para esta instancia. Usa lenguaje claro para stakeholders.

2. **technical_explanation** (string, 1 párrafo detallado): Explicación técnica de cómo cada 
   feature contribuyó a la predicción. Interpreta los signos (+/-) y magnitudes.

3. **key_insights** (array de 3-5 strings): Insights específicos sobre esta instancia. 
   Ej: "La feature X fue el factor decisivo", "El modelo está muy/meno seguro que el promedio".

4. **driving_factors** (array de 2-3 strings): Los 2-3 factores principales que impulsaron 
   la predicción, en orden de importancia.

5. **anomalies** (array de 0-2 strings): Contribuciones inusuales o sorprendentes, si las hay.

6. **confidence_assessment** (string): Evaluación de qué tan confiable es esta predicción 
   específica, considerando la confianza del modelo y la consistencia de las contribuciones.

Responde SOLO con JSON válido, sin texto adicional antes o después."""

    @staticmethod
    def comparison_explanation(
        context: PromptContext,
        method_comparisons: Dict[str, Dict],
    ) -> str:
        """Prompt para comparar múltiples métodos de explicación."""
        comparisons_str = "\n".join([
            f"### {method.upper()}\nTop features: " + 
            ", ".join([f"{name} ({imp:.3f})" for name, imp in data.get("top_features", [])[:5]])
            for method, data in method_comparisons.items()
        ])
        
        return f"""## Contexto del Análisis
- **Dataset**: {context.dataset_name}
- **Modelo**: {context.model_name}
- **Métodos comparados**: {', '.join(method_comparisons.keys())}

## Resultados por Método
{comparisons_str}

## Tu Tarea
Genera una narrativa comparativa en formato JSON:

1. **executive_summary** (string, 2-3 oraciones): Resumen de concordancias y diferencias 
   entre los métodos.

2. **consensus_features** (array de strings): Features que TODOS los métodos identifican 
   como importantes.

3. **method_disagreements** (array de strings): Casos donde los métodos difieren y posibles 
   razones.

4. **recommended_method** (string): Qué método recomendarías para este caso y por qué.

5. **technical_notes** (string, 1 párrafo): Notas técnicas sobre las diferencias entre 
   los métodos (SHAP = teoría de juegos, LIME = aproximación local, ELI5 = permutación).

Responde SOLO con JSON válido."""


class StaticFallback:
    """Genera narrativas estáticas cuando el LLM falla."""

    @staticmethod
    def global_narration(context: PromptContext) -> Dict:
        """Narrativa estática para explicación global."""
        top_3 = context.top_features[:3]
        features_list = ", ".join([f"**{name}**" for name, _ in top_3])
        
        return {
            "executive_summary": (
                f"El modelo {context.model_name} identifica {features_list} como los factores "
                f"más determinantes para sus predicciones en el dataset {context.dataset_name}. "
                f"Estas features explican la mayor parte de la variabilidad en las predicciones del modelo."
            ),
            "technical_explanation": (
                f"Análisis {context.method.upper()} global sobre {context.model_name} "
                f"(task: {context.task}). Las importancias calculadas indican la contribución "
                f"promedio de cada feature a las predicciones del modelo. "
                f"Top 3: {', '.join([f'{n}={v:.4f}' for n, v in top_3])}."
            ),
            "key_insights": [
                f"{top_3[0][0]} es la feature más influyente (importancia: {top_3[0][1]:.4f})" if top_3 else "N/A",
                f"El modelo tiene {context.metrics.get('accuracy', 0):.1%} de accuracy" if 'accuracy' in context.metrics else "N/A",
                f"Las top 3 features concentran la mayor parte del poder predictivo",
            ],
            "caveats": [
                "Importancia no implica causalidad",
                f"Resultados específicos al dataset {context.dataset_name}",
                "Las interacciones entre features no se capturan en este análisis",
            ],
            "recommendations": [
                "Priorizar la recolección de datos de las features más importantes",
                "Investigar relaciones causales más allá de las correlaciones",
            ],
            "_fallback_used": True,
        }

    @staticmethod
    def local_narration(context: PromptContext) -> Dict:
        """Narrativa estática para explicación local."""
        top_3 = context.top_features[:3]
        positive = [(n, v) for n, v in top_3 if v > 0]
        negative = [(n, v) for n, v in top_3 if v < 0]
        
        confidence_str = f"{context.confidence:.1%}" if context.confidence else "N/A"
        
        pos_str = ", ".join([f"{n}" for n, _ in positive]) if positive else "ninguna"
        neg_str = ", ".join([f"{n}" for n, _ in negative]) if negative else "ninguna"
        
        return {
            "executive_summary": (
                f"Para la instancia #{context.instance_index}, el modelo predijo "
                f"**{context.prediction}** con {confidence_str} de confianza. "
                f"Las features que más empujaron hacia esta predicción fueron: {pos_str}. "
                f"Las que se opusieron: {neg_str}."
            ),
            "technical_explanation": (
                f"Explicación local {context.method.upper()} para instancia #{context.instance_index}. "
                f"Valor base: {context.base_value}. "
                f"Contribuciones top: {', '.join([f'{n}={v:+.4f}' for n, v in top_3])}."
            ),
            "key_insights": [
                f"Predicción: {context.prediction} (confianza: {confidence_str})",
                f"Factor principal: {top_3[0][0]} ({top_3[0][1]:+.4f})" if top_3 else "N/A",
                f"El modelo está {'muy' if context.confidence and context.confidence > 0.8 else 'poco'} seguro",
            ],
            "driving_factors": [
                f"{n} ({v:+.4f})" for n, v in top_3[:3]
            ],
            "anomalies": [],
            "confidence_assessment": (
                f"Confianza del modelo: {confidence_str}. "
                f"La consistencia de las contribuciones sugiere una predicción "
                f"{'robusta' if context.confidence and context.confidence > 0.8 else 'incierta'}."
            ),
            "_fallback_used": True,
        }