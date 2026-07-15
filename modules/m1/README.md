# Módulo M1: XAI Business

## Descripción
Explicabilidad para modelos tabulares usando SHAP, LIME y ELI5, con narrativas generadas por LLM.

## Datasets soportados
| Dataset | Tarea | Descripción |
|---------|-------|-------------|
| breast_cancer | Clasificación | Diagnóstico de cáncer de mama (30 features) |
| adult_income | Clasificación | Predicción de ingreso >50K (features mixtas) |
| california_housing | Regresión | Valor mediano de viviendas en California |

## Modelos disponibles
| Modelo | Tipo | Descripción |
|--------|------|-------------|
| xgboost | Gradient Boosting | Alto rendimiento, optimizado |
| random_forest | Ensemble | Robusto, interpretable |
| logistic_regression | Lineal | Baseline interpretable |

## Métodos de explicación
- **SHAP**: TreeExplainer (XGB/RF), LinearExplainer (LR)
- **LIME**: LimeTabularExplainer con discretización
- **ELI5**: Permutation Importance + explicaciones locales

## Flujo de trabajo
1. Cargar dataset → 2. Entrenar modelo → 3. Generar explicaciones → 4. Narrativa LLM

## Uso en código
```python
from modules.m1.services import M1Service

service = M1Service()
result = service.run_full_pipeline("breast_cancer", "xgboost", ["shap", "lime"])