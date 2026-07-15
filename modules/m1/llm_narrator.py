"""Narrador LLM para explicaciones XAI."""
import json
from typing import Any, Dict, List, Optional
from loguru import logger

from core.llm_gateway import LLMGateway, get_llm_gateway
from modules.m1.explainers import Explanation
from modules.m1.prompts import PromptContext, PromptTemplates, StaticFallback


class Narrator:
    """Genera narrativas en lenguaje natural a partir de explicaciones XAI."""

    def __init__(
        self,
        llm_gateway: Optional[LLMGateway] = None,
        module_id: str = "m1",
        use_fallback: bool = True,
    ):
        self.llm_gateway = llm_gateway or get_llm_gateway()
        self.module_id = module_id
        self.use_fallback = use_fallback
        self._cache_stats = {"hits": 0, "misses": 0, "fallbacks": 0}

    def narrate(
        self,
        explanation: Explanation,
        dataset_metadata: Dict[str, Any],
        model_metadata: Dict[str, Any],
        level: str = "full",
    ) -> Dict[str, Any]:
        """Genera narrativa para una explicación."""
        logger.info(f"Narrator.narrate() llamado con method={explanation.method}, type={explanation.explanation_type}")
        
        # Construir contexto
        context = self._build_context(explanation, dataset_metadata, model_metadata)

        # Seleccionar prompt
        if explanation.explanation_type == "global":
            prompt = PromptTemplates.global_explanation(context)
            fallback_fn = StaticFallback.global_narration
        else:
            prompt = PromptTemplates.local_explanation(context)
            fallback_fn = StaticFallback.local_narration

        # Intentar LLM, con fallback si falla
        try:
            logger.info(f"Llamando a LLM Gateway para {explanation.method}...")
            response = self.llm_gateway.complete(
                prompt=prompt,
                system_prompt=PromptTemplates.SYSTEM_PROMPT,
                module_id=self.module_id,
                temperature=0.3,
                max_tokens=800,
                use_cache=True,
            )
            narration = self._parse_response(response)
            self._cache_stats["misses"] += 1
            logger.info(f"✅ LLM respondió exitosamente para {explanation.method}")
        except Exception as e:
            logger.warning(f"❌ LLM falló para {explanation.method}: {e}")
            logger.info("Usando fallback estático...")
            narration = fallback_fn(context)
            self._cache_stats["fallbacks"] += 1

        # Enriquecer con metadata
        narration["metadata"] = {
            "method": explanation.method,
            "explanation_type": explanation.explanation_type,
            "model_name": explanation.model_name,
            "task": explanation.task,
            "level": level,
            "instance_index": explanation.instance_index,
        }

        # Filtrar por nivel si es necesario
        if level == "executive":
            narration = {
                "executive_summary": narration.get("executive_summary", ""),
                "key_insights": narration.get("key_insights", []),
                "metadata": narration["metadata"],
            }
        elif level == "technical":
            narration = {
                "technical_explanation": narration.get("technical_explanation", ""),
                "key_insights": narration.get("key_insights", []),
                "caveats": narration.get("caveats", []),
                "metadata": narration["metadata"],
            }

        logger.info(f"Narrativa completada para {explanation.method} ({explanation.explanation_type})")
        return narration

    def narrate_comparison(
        self,
        explanations: Dict[str, Explanation],
        dataset_metadata: Dict[str, Any],
        model_metadata: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Genera narrativa comparativa entre múltiples métodos."""
        if len(explanations) < 2:
            raise ValueError("Se necesitan al menos 2 métodos para comparar")

        # Construir comparaciones
        method_comparisons = {}
        for method, exp in explanations.items():
            if exp.explanation_type == "global" and exp.feature_importances:
                top_features = sorted(
                    exp.feature_importances.items(),
                    key=lambda x: x[1],
                    reverse=True,
                )[:5]
                method_comparisons[method] = {"top_features": top_features}

        if not method_comparisons:
            raise ValueError("No hay explicaciones globales válidas para comparar")

        # Usar contexto del primer método
        first_exp = next(iter(explanations.values()))
        context = self._build_context(first_exp, dataset_metadata, model_metadata)

        prompt = PromptTemplates.comparison_explanation(context, method_comparisons)

        try:
            response = self.llm_gateway.complete(
                prompt=prompt,
                system_prompt=PromptTemplates.SYSTEM_PROMPT,
                module_id=self.module_id,
                temperature=0.3,
                max_tokens=800,
                use_cache=True,
            )
            narration = self._parse_response(response)
        except Exception as e:
            logger.warning(f"LLM falló en comparación: {e}")
            narration = self._static_comparison(method_comparisons)

        narration["metadata"] = {
            "methods_compared": list(explanations.keys()),
            "comparison_type": "global",
        }
        return narration

    def _build_context(
        self,
        explanation: Explanation,
        dataset_metadata: Dict[str, Any],
        model_metadata: Dict[str, Any],
    ) -> PromptContext:
        """Construye contexto enriquecido para el prompt."""
        # Top features según tipo de explicación
        if explanation.explanation_type == "global" and explanation.feature_importances:
            top_features = sorted(
                explanation.feature_importances.items(),
                key=lambda x: x[1],
                reverse=True,
            )
        elif explanation.explanation_type == "local" and explanation.local_explanation:
            top_features = sorted(
                explanation.local_explanation.items(),
                key=lambda x: abs(x[1]),
                reverse=True,
            )
        else:
            top_features = []

        return PromptContext(
            dataset_name=dataset_metadata.get("name", "unknown"),
            dataset_description=dataset_metadata.get("description", ""),
            model_name=explanation.model_name,
            model_type=model_metadata.get("type", "unknown"),
            task=explanation.task,
            metrics=model_metadata.get("metrics", {}),
            method=explanation.method,
            explanation_type=explanation.explanation_type,
            top_features=top_features,
            feature_names=explanation.feature_names,
            prediction=explanation.prediction,
            confidence=explanation.confidence,
            instance_index=explanation.instance_index,
            base_value=explanation.base_value,
        )

    def _parse_response(self, response: str) -> Dict[str, Any]:
        """Parsea la respuesta JSON del LLM."""
        # Limpiar posibles markdown code blocks
        cleaned = response.strip()
        if cleaned.startswith("```"):
            lines = cleaned.split("\n")
            # Remover primera y última línea (```json y ```)
            if lines[-1].strip() == "```":
                lines = lines[1:-1]
            elif lines[0].startswith("```"):
                lines = lines[1:]
            cleaned = "\n".join(lines)

        try:
            return json.loads(cleaned)
        except json.JSONDecodeError as e:
            logger.warning(f"Error parseando JSON del LLM: {e}. Respuesta: {cleaned[:200]}...")
            # Intentar extraer JSON del texto
            import re
            json_match = re.search(r'\{.*\}', cleaned, re.DOTALL)
            if json_match:
                try:
                    return json.loads(json_match.group())
                except Exception:
                    pass
            raise ValueError(f"No se pudo parsear respuesta del LLM como JSON")

    def _static_comparison(self, method_comparisons: Dict) -> Dict[str, Any]:
        """Narrativa estática para comparación."""
        all_top_features = {}
        for method, data in method_comparisons.items():
            for name, _ in data.get("top_features", []):
                all_top_features[name] = all_top_features.get(name, 0) + 1

        consensus = [name for name, count in all_top_features.items() 
                    if count == len(method_comparisons)]
        
        return {
            "executive_summary": (
                f"Se compararon {len(method_comparisons)} métodos de explicación: "
                f"{', '.join(method_comparisons.keys())}. "
                f"{'Hay consenso' if consensus else 'Hay diferencias'} en las features más importantes."
            ),
            "consensus_features": consensus if consensus else ["Ningún consenso total"],
            "method_disagreements": [
                "Los métodos pueden diferir debido a sus fundamentos teóricos distintos"
            ],
            "recommended_method": list(method_comparisons.keys())[0],
            "technical_notes": (
                "SHAP se basa en teoría de juegos (valores Shapley), LIME aproxima localmente "
                "con modelos interpretables, ELI5 usa permutación de features."
            ),
            "_fallback_used": True,
        }

    def get_stats(self) -> Dict[str, int]:
        """Retorna estadísticas de uso."""
        return {
            **self._cache_stats,
            "llm_cache_stats": self.llm_gateway.get_cache_stats(),
        }