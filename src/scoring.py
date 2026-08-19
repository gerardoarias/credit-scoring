"""
Modulo de scoring para Credit Scoring
Calcula el score crediticio basado en probabilidades del modelo
"""

import pandas as pd
import numpy as np
from typing import Dict, Tuple


# ============================================================================
# CONFIGURACION DEL SCORE
# ============================================================================

SCORE_CONFIG = {
    "min_score": 300,      # Score minimo (riesgo maximo)
    "max_score": 850,      # Score maximo (riesgo minimo)
    "base_score": 600,     # Score base
    "pdo": 20,             # Points to Double Odds
    "base_odds": 50,       # Odds base (probabilidad 1:50)
}

# Categorias de score
SCORE_CATEGORIES = {
    "Excelente": (750, 850),
    "Bueno": (700, 749),
    "Regular": (650, 699),
    "Aceptable": (600, 649),
    "Riesgoso": (300, 599)
}


def probability_to_score(
    probability: float,
    min_score: int = SCORE_CONFIG["min_score"],
    max_score: int = SCORE_CONFIG["max_score"],
    pdo: int = SCORE_CONFIG["pdo"],
    base_score: int = SCORE_CONFIG["base_score"],
    base_odds: int = SCORE_CONFIG["base_odds"]
) -> int:
    """
    Convierte una probabilidad de default a un score crediticio.

    Usa transformacion logaritmica estandar de scorecards bancarios.
    A mayor probabilidad de default, menor score.

    Args:
        probability: Probabilidad de default (0-1)
        min_score: Score minimo
        max_score: Score maximo
        pdo: Points to Double Odds
        base_score: Score base
        base_odds: Odds base

    Returns:
        Score crediticio (entero)
    """
    # Evitar division por cero
    prob = np.clip(probability, 0.0001, 0.9999)

    # Calcular odds (no default / default)
    odds = (1 - prob) / prob

    # Calcular score usando transformacion logaritmica
    # Score mas alto = menor probabilidad de default
    score = pdo * np.log2(odds / base_odds) + base_score

    # Limitar al rango valido
    score = int(np.clip(score, min_score, max_score))

    return score


def probability_to_score_percentile(
    probability: float,
    prob_min: float = 0.0,
    prob_max: float = 1.0,
    min_score: int = SCORE_CONFIG["min_score"],
    max_score: int = SCORE_CONFIG["max_score"]
) -> int:
    """
    Convierte probabilidad a score usando mapeo lineal invertido.
    Util cuando las probabilidades estan concentradas.

    Args:
        probability: Probabilidad de default
        prob_min: Probabilidad minima del rango
        prob_max: Probabilidad maxima del rango
        min_score: Score minimo
        max_score: Score maximo

    Returns:
        Score crediticio
    """
    prob = np.clip(probability, prob_min, prob_max)
    # Mapeo lineal invertido: mayor prob = menor score
    score = max_score - (prob - prob_min) / (prob_max - prob_min) * (max_score - min_score)
    return int(np.clip(score, min_score, max_score))


def get_risk_category(score: int) -> str:
    """
    Obtiene la categoria de riesgo basada en el score.

    Args:
        score: Score crediticio

    Returns:
        Categoria de riesgo
    """
    for category, (min_val, max_val) in SCORE_CATEGORIES.items():
        if min_val <= score <= max_val:
            return category
    return "Sin categoria"


def calculate_credit_score(
    model,
    X: pd.DataFrame,
    scaler=None,
    encoders: Dict = None,
    use_percentile: bool = True
) -> pd.DataFrame:
    """
    Calcula el score crediticio para un conjunto de clientes.

    Args:
        model: Modelo entrenado
        X: Features de entrada
        scaler: Scaler para transformar features
        encoders: Encoders para variables categoricas
        use_percentile: Si True, usa mapeo por percentil para mejor distribucion

    Returns:
        DataFrame con scores y categorias
    """
    # Obtener probabilidades
    probabilities = model.predict_proba(X)[:, 1]

    if use_percentile and len(probabilities) > 10:
        # Usar percentiles para mejor distribucion
        prob_min = np.percentile(probabilities, 1)
        prob_max = np.percentile(probabilities, 99)
        scores = [probability_to_score_percentile(prob, prob_min, prob_max)
                  for prob in probabilities]
    else:
        # Usar transformacion logaritmica estandar
        scores = [probability_to_score(prob) for prob in probabilities]

    # Obtener categorias
    categories = [get_risk_category(score) for score in scores]

    # Crear DataFrame resultado
    result = pd.DataFrame({
        "probabilidad_default": probabilities,
        "score_crediticio": scores,
        "categoria_riesgo": categories
    })

    return result


def score_single_client(
    client_data: pd.Series,
    model,
    feature_names: list,
    scaler=None,
    encoders: Dict = None
) -> Dict:
    """
    Calcula el score para un cliente individual.

    Args:
        client_data: Datos del cliente (Serie)
        model: Modelo entrenado
        feature_names: Nombres de features esperadas
        scaler: Scaler
        encoders: Encoders

    Returns:
        Diccionario con score y detalles
    """
    # Asegurar que los datos tengan las features correctas
    client_df = pd.DataFrame([client_data])

    # Agregar features faltantes con 0
    for col in feature_names:
        if col not in client_df.columns:
            client_df[col] = 0

    # Reordenar columnas
    client_df = client_df[feature_names]

    # Obtener probabilidad
    probability = model.predict_proba(client_df)[0, 1]

    # Obtener score
    score = probability_to_score(probability)

    # Obtener categoria
    category = get_risk_category(score)

    # Determinar decision
    decision = "APROBADO" if score >= 650 else "RECHAZADO"

    return {
        "probabilidad_default": round(probability, 4),
        "score_crediticio": score,
        "categoria_riesgo": category,
        "decision": decision,
        "riesgo": "BAJO" if score >= 700 else ("MEDIO" if score >= 650 else "ALTO")
    }


def get_score_distribution(scores: pd.Series) -> pd.DataFrame:
    """
    Obtiene la distribucion de scores por categoria.

    Args:
        scores: Serie de scores

    Returns:
        DataFrame con distribucion
    """
    categories = [get_risk_category(score) for score in scores]
    dist = pd.Series(categories).value_counts()

    result = pd.DataFrame({
        "categoria": dist.index,
        "cantidad": dist.values,
        "porcentaje": (dist.values / len(scores) * 100).round(2)
    })

    return result


def print_score_summary(scores_df: pd.DataFrame) -> None:
    """
    Imprime un resumen de los scores.

    Args:
        scores_df: DataFrame con scores
    """
    print("\n" + "=" * 60)
    print("RESUMEN DE SCORES CREDITICIOS")
    print("=" * 60)

    print(f"\nTotal de clientes: {len(scores_df)}")

    print("\nEstadisticas del Score:")
    print(f"  Promedio:   {scores_df['score_crediticio'].mean():.1f}")
    print(f"  Mediana:    {scores_df['score_crediticio'].median():.1f}")
    print(f"  Minimo:     {scores_df['score_crediticio'].min()}")
    print(f"  Maximo:     {scores_df['score_crediticio'].max()}")
    print(f"  Desv. Est.: {scores_df['score_crediticio'].std():.1f}")

    print("\nDistribucion por Categoria:")
    dist = get_score_distribution(scores_df["score_crediticio"])
    print(dist.to_string(index=False))

    print("\nProbabilidad de Default:")
    print(f"  Promedio:   {scores_df['probabilidad_default'].mean():.4f}")
    print(f"  Mediana:    {scores_df['probabilidad_default'].median():.4f}")
