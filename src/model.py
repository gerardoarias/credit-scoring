"""
Modulo de modelo para Credit Scoring
Entrenamiento y evaluacion de Regresion Logistica
"""

import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report,
    roc_curve
)
import joblib
from typing import Dict, Tuple, Any
from pathlib import Path


def train_model(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    C: float = 1.0,
    max_iter: int = 1000,
    random_state: int = 42
) -> LogisticRegression:
    """
    Entrena un modelo de Regresion Logistica.

    Args:
        X_train: Features de entrenamiento
        y_train: Target de entrenamiento
        C: Inverso de la fuerza de regularizacion
        max_iter: Numero maximo de iteraciones
        random_state: Semilla para reproducibilidad

    Returns:
        Modelo entrenado
    """
    model = LogisticRegression(
        C=C,
        max_iter=max_iter,
        random_state=random_state,
        solver="lbfgs",
        class_weight="balanced"  # Manejar desbalance de clases
    )

    model.fit(X_train, y_train)

    return model


def evaluate_model(
    model: LogisticRegression,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    threshold: float = 0.5
) -> Dict[str, Any]:
    """
    Evalua el rendimiento del modelo.

    Args:
        model: Modelo entrenado
        X_test: Features de prueba
        y_test: Target de prueba
        threshold: Umbral de clasificacion

    Returns:
        Diccionario con metricas de evaluacion
    """
    # Predicciones
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    y_pred = (y_pred_proba >= threshold).astype(int)

    # Metricas
    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        "f1_score": f1_score(y_test, y_pred, zero_division=0),
        "auc_roc": roc_auc_score(y_test, y_pred_proba),
        "confusion_matrix": confusion_matrix(y_test, y_pred),
        "classification_report": classification_report(y_test, y_pred),
        "threshold": threshold,
        "n_test": len(y_test)
    }

    # Gini coefficient
    metrics["gini"] = 2 * metrics["auc_roc"] - 1

    # KS statistic
    fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
    metrics["ks_statistic"] = np.max(tpr - fpr)

    return metrics


def find_optimal_threshold(
    model: LogisticRegression,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    metric: str = "f1"
) -> float:
    """
    Encuentra el umbral optimo basado en una metrica.

    Args:
        model: Modelo entrenado
        X_test: Features de prueba
        y_test: Target de prueba
        metric: Metrica a optimizar ('f1', 'recall', 'precision')

    Returns:
        Umbral optimo
    """
    y_pred_proba = model.predict_proba(X_test)[:, 1]

    thresholds = np.arange(0.1, 0.9, 0.01)
    best_threshold = 0.5
    best_score = 0

    for thresh in thresholds:
        y_pred = (y_pred_proba >= thresh).astype(int)

        if metric == "f1":
            score = f1_score(y_test, y_pred, zero_division=0)
        elif metric == "recall":
            score = recall_score(y_test, y_pred, zero_division=0)
        elif metric == "precision":
            score = precision_score(y_test, y_pred, zero_division=0)
        else:
            raise ValueError(f"Metrica no soportada: {metric}")

        if score > best_score:
            best_score = score
            best_threshold = thresh

    return best_threshold


def get_model_coefficients(
    model: LogisticRegression,
    feature_names: list
) -> pd.DataFrame:
    """
    Obtiene los coeficientes del modelo.

    Args:
        model: Modelo entrenado
        feature_names: Nombres de las features

    Returns:
        DataFrame con coeficientes
    """
    coef_df = pd.DataFrame({
        "feature": feature_names,
        "coefficient": model.coef_[0],
        "odds_ratio": np.exp(model.coef_[0]),
        "abs_coefficient": np.abs(model.coef_[0])
    })

    coef_df = coef_df.sort_values("abs_coefficient", ascending=False)
    coef_df = coef_df.reset_index(drop=True)

    return coef_df


def save_model(
    model: LogisticRegression,
    scaler: Any,
    encoders: Dict,
    feature_names: list,
    output_dir: str = "models"
) -> None:
    """
    Guarda el modelo y sus componentes.

    Args:
        model: Modelo entrenado
        scaler: Scaler usado
        encoders: Encoders usados
        feature_names: Nombres de features
        output_dir: Directorio de salida
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Guardar modelo
    joblib.dump(model, output_path / "modelo_credit_scoring.pkl")

    # Guardar scaler
    joblib.dump(scaler, output_path / "scaler.pkl")

    # Guardar encoders
    joblib.dump(encoders, output_path / "encoders.pkl")

    # Guardar feature names
    joblib.dump(feature_names, output_path / "feature_names.pkl")

    print(f"Modelo guardado en: {output_path}")


def load_model(
    model_dir: str = "models"
) -> Tuple[LogisticRegression, Any, Dict, list]:
    """
    Carga un modelo guardado.

    Args:
        model_dir: Directorio del modelo

    Returns:
        Tuple de (model, scaler, encoders, feature_names)
    """
    model_path = Path(model_dir)

    model = joblib.load(model_path / "modelo_credit_scoring.pkl")
    scaler = joblib.load(model_path / "scaler.pkl")
    encoders = joblib.load(model_path / "encoders.pkl")
    feature_names = joblib.load(model_path / "feature_names.pkl")

    return model, scaler, encoders, feature_names


def print_evaluation_summary(metrics: Dict[str, Any]) -> None:
    """
    Imprime un resumen de las metricas de evaluacion.

    Args:
        metrics: Diccionario con metricas
    """
    print("\n" + "=" * 60)
    print("RESUMEN DE EVALUACION DEL MODELO")
    print("=" * 60)

    print(f"\nMetricas Principales:")
    print(f"  AUC-ROC:     {metrics['auc_roc']:.4f}")
    print(f"  Gini:        {metrics['gini']:.4f}")
    print(f"  KS Statistic:{metrics['ks_statistic']:.4f}")

    print(f"\nMetricas de Clasificacion (umbral={metrics['threshold']:.2f}):")
    print(f"  Accuracy:    {metrics['accuracy']:.4f}")
    print(f"  Precision:   {metrics['precision']:.4f}")
    print(f"  Recall:      {metrics['recall']:.4f}")
    print(f"  F1-Score:    {metrics['f1_score']:.4f}")

    print(f"\nTamanio del conjunto de prueba: {metrics['n_test']}")

    print("\nMatriz de Confusion:")
    cm = metrics["confusion_matrix"]
    print(f"  TN={cm[0,0]:5d}  FP={cm[0,1]:5d}")
    print(f"  FN={cm[1,0]:5d}  TP={cm[1,1]:5d}")

    print("\nReporte de Clasificacion:")
    print(metrics["classification_report"])
