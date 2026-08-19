"""
Modulo de explicabilidad para Credit Scoring
Usa SHAP para explicar predicciones individuales y globales
"""

import pandas as pd
import numpy as np
import shap
import matplotlib.pyplot as plt
from typing import Dict, Any, Optional


def create_explainer(
    model,
    X_background: pd.DataFrame,
    feature_names: list
) -> shap.Explainer:
    """
    Crea un explainer SHAP para el modelo.

    Args:
        model: Modelo entrenado
        X_background: Datos de fondo para el explainer
        feature_names: Nombres de las features

    Returns:
        Explainer SHAP
    """
    # Para regresion logistica, usar LinearExplainer
    # Convertir a numpy array para evitar problemas de compatibilidad
    X_bg_array = np.asarray(X_background, dtype=np.float64)
    explainer = shap.LinearExplainer(model, X_bg_array)
    return explainer


def explain_prediction(
    model,
    client_data: pd.Series,
    X_background: pd.DataFrame,
    feature_names: list,
    client_index: int = 0
) -> Dict[str, Any]:
    """
    Explica la prediccion para un cliente individual.

    Args:
        model: Modelo entrenado
        client_data: Datos del cliente
        X_background: Datos de fondo
        feature_names: Nombres de features
        client_index: Indice del cliente

    Returns:
        Diccionario con explicacion
    """
    # Crear explainer
    explainer = create_explainer(model, X_background, feature_names)

    # Preparar datos del cliente
    client_df = pd.DataFrame([client_data])
    for col in feature_names:
        if col not in client_df.columns:
            client_df[col] = 0
    client_df = client_df[feature_names]

    # Obtener SHAP values
    shap_values = explainer.shap_values(client_df)

    # Obtener prediccion
    prob = model.predict_proba(client_df)[0, 1]

    # Crear explicacion
    explanation = {
        "probabilidad_default": round(prob, 4),
        "shap_values": shap_values[0],
        "feature_names": feature_names,
        "feature_values": client_df.values[0],
        "base_value": explainer.expected_value,
        "prediction": prob
    }

    # Top features positivas y negativas
    feature_importance = pd.DataFrame({
        "feature": feature_names,
        "shap_value": shap_values[0],
        "feature_value": client_df.values[0]
    }).sort_values("shap_value", ascending=False)

    explanation["top_positive_factors"] = feature_importance.head(5).to_dict("records")
    explanation["top_negative_factors"] = feature_importance.tail(5).to_dict("records")

    return explanation


def feature_importance(
    model,
    X: pd.DataFrame,
    feature_names: list,
    top_n: int = 10
) -> pd.DataFrame:
    """
    Calcula la importancia global de las features.

    Args:
        model: Modelo entrenado
        X: Datos de entrada
        feature_names: Nombres de features
        top_n: Numero de top features a retornar

    Returns:
        DataFrame con importancia de features
    """
    # Crear explainer
    explainer = create_explainer(model, X, feature_names)

    # Obtener SHAP values para todas las muestras
    X_array = np.asarray(X, dtype=np.float64)
    shap_values = explainer.shap_values(X_array)

    # Calcular importancia promedio (valor absoluto promedio)
    shap_array = np.asarray(shap_values, dtype=np.float64)
    importance = np.abs(shap_array).mean(axis=0)

    # Calcular porcentajes
    total = importance.sum()
    importance_pct = np.array([round(float(x / total * 100), 2) for x in importance])

    # Crear DataFrame
    importance_df = pd.DataFrame({
        "feature": feature_names,
        "importance": importance,
        "importance_pct": importance_pct
    }).sort_values("importance", ascending=False)

    return importance_df.head(top_n)


def plot_shap_summary(
    model,
    X: pd.DataFrame,
    feature_names: list,
    max_display: int = 10,
    save_path: Optional[str] = None
) -> None:
    """
    Genera grafica de resumen SHAP.

    Args:
        model: Modelo entrenado
        X: Datos de entrada
        feature_names: Nombres de features
        max_display: Maximo de features a mostrar
        save_path: Ruta para guardar la grafica
    """
    # Crear explainer
    explainer = create_explainer(model, X, feature_names)

    # Obtener SHAP values
    shap_values = explainer.shap_values(X)

    # Crear grafica
    plt.figure(figsize=(10, 8))
    shap.summary_plot(
        shap_values,
        X,
        feature_names=feature_names,
        max_display=max_display,
        show=False
    )

    plt.title("SHAP Summary Plot - Feature Importance", fontsize=14)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Grafica guardada en: {save_path}")

    plt.show()


def plot_shap_bar(
    model,
    X: pd.DataFrame,
    feature_names: list,
    max_display: int = 10,
    save_path: Optional[str] = None
) -> None:
    """
    Genera grafica de barras de importancia SHAP.

    Args:
        model: Modelo entrenado
        X: Datos de entrada
        feature_names: Nombres de features
        max_display: Maximo de features a mostrar
        save_path: Ruta para guardar la grafica
    """
    # Crear explainer
    explainer = create_explainer(model, X, feature_names)

    # Obtener SHAP values
    shap_values = explainer.shap_values(X)

    # Crear grafica
    plt.figure(figsize=(10, 6))
    shap.summary_plot(
        shap_values,
        X,
        feature_names=feature_names,
        plot_type="bar",
        max_display=max_display,
        show=False
    )

    plt.title("SHAP Feature Importance", fontsize=14)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Grafica guardada en: {save_path}")

    plt.show()


def explain_text(
    explanation: Dict[str, Any],
    top_n: int = 5
) -> str:
    """
    Genera una explicacion en texto plano.

    Args:
        explanation: Diccionario con explicacion
        top_n: Numero de factores a mostrar

    Returns:
        String con explicacion
    """
    prob = explanation["probabilidad_default"]

    text = f"=== EXPLICACIÓN DE PREDICCIÓN ===\n\n"
    text += f"Probabilidad de Default: {prob:.2%}\n"
    text += f"Nivel de Riesgo: {'ALTO' if prob > 0.3 else ('MEDIO' if prob > 0.15 else 'BAJO')}\n\n"

    text += "Factores que AUMENTAN el riesgo:\n"
    for i, factor in enumerate(explanation["top_negative_factors"][:top_n], 1):
        text += f"  {i}. {factor['feature']}: {factor['shap_value']:.4f}\n"

    text += "\nFactores que DISMINUYEN el riesgo:\n"
    for i, factor in enumerate(explanation["top_positive_factors"][:top_n], 1):
        text += f"  {i}. {factor['feature']}: {factor['shap_value']:.4f}\n"

    return text


def print_explanation_summary(explanations: list) -> None:
    """
    Imprime un resumen de explicaciones para multiples clientes.

    Args:
        explanations: Lista de diccionarios con explicaciones
    """
    print("\n" + "=" * 60)
    print("RESUMEN DE EXPLICACIONES")
    print("=" * 60)

    for i, exp in enumerate(explanations, 1):
        print(f"\nCliente {i}:")
        print(f"  Probabilidad Default: {exp['probabilidad_default']:.2%}")
        print(f"  Top Factor Riesgo: {exp['top_negative_factors'][0]['feature']}")
        print(f"  Top Factor Seguridad: {exp['top_positive_factors'][0]['feature']}")
