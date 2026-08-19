"""
Modulo de preprocesamiento para Credit Scoring
Maneja limpieza de datos, encoding y transformaciones
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from typing import Tuple, Dict, List


def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    Maneja valores faltantes en el dataset.

    Args:
        df: DataFrame de entrada

    Returns:
        DataFrame sin valores faltantes
    """
    df_clean = df.copy()

    # Imputar numericas con mediana
    numeric_cols = df_clean.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        if df_clean[col].isnull().sum() > 0:
            df_clean[col] = df_clean[col].fillna(df_clean[col].median())

    # Imputar categoricas con moda
    categorical_cols = df_clean.select_dtypes(include=["object", "category"]).columns
    for col in categorical_cols:
        if df_clean[col].isnull().sum() > 0:
            df_clean[col] = df_clean[col].fillna(df_clean[col].mode()[0])

    return df_clean


def encode_categorical_features(
    df: pd.DataFrame,
    categorical_columns: List[str],
    fit_encoders: bool = True,
    encoders: Dict = None
) -> Tuple[pd.DataFrame, Dict]:
    """
    Codifica variables categoricas usando One-Hot Encoding.

    Args:
        df: DataFrame de entrada
        categorical_columns: Lista de columnas categoricas
        fit_encoders: Si True, ajusta los encoders
        encoders: Diccionario de encoders pre-ajustados

    Returns:
        Tuple de (DataFrame codificado, diccionario de encoders)
    """
    df_encoded = df.copy()

    if encoders is None:
        encoders = {}

    for col in categorical_columns:
        if col in df_encoded.columns:
            if fit_encoders:
                dummies = pd.get_dummies(df_encoded[col], prefix=col, drop_first=True)
                encoders[col] = df_encoded[col].unique().tolist()
            else:
                dummies = pd.get_dummies(df_encoded[col], prefix=col, drop_first=True)
                # Asegurar que las mismas columnas esten presentes
                for dummy_col in dummies.columns:
                    if dummy_col not in df_encoded.columns:
                        df_encoded[dummy_col] = 0

            df_encoded = pd.concat([df_encoded.drop(col, axis=1), dummies], axis=1)

    return df_encoded, encoders


def scale_features(
    df: pd.DataFrame,
    numeric_columns: List[str],
    fit_scaler: bool = True,
    scaler: StandardScaler = None
) -> Tuple[pd.DataFrame, StandardScaler]:
    """
    Estandariza variables numericas.

    Args:
        df: DataFrame de entrada
        numeric_columns: Lista de columnas numericas a escalar
        fit_scaler: Si True, ajusta el scaler
        scaler: Scaler pre-ajustado

    Returns:
        Tuple de (DataFrame escalado, scaler)
    """
    df_scaled = df.copy()

    if scaler is None:
        scaler = StandardScaler()

    if fit_scaler:
        df_scaled[numeric_columns] = scaler.fit_transform(df_scaled[numeric_columns])
    else:
        df_scaled[numeric_columns] = scaler.transform(df_scaled[numeric_columns])

    return df_scaled, scaler


def preprocess_data(
    df: pd.DataFrame,
    target_col: str = "default",
    test_size: float = 0.2,
    random_state: int = 42,
    fit: bool = True,
    encoders: Dict = None,
    scaler: StandardScaler = None
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, Dict, StandardScaler]:
    """
    Pipeline completo de preprocesamiento.

    Args:
        df: DataFrame de entrada
        target_col: Nombre de la columna target
        test_size: Proporcion de datos de prueba
        random_state: Semilla para reproducibilidad
        fit: Si True, ajusta transformadores
        encoders: Encoders pre-ajustados
        scaler: Scaler pre-ajustado

    Returns:
        Tuple de (X_train, X_test, y_train, y_test, encoders, scaler)
    """
    # Copiar para no modificar el original
    df_processed = df.copy()

    # Separar target
    y = df_processed[target_col]
    X = df_processed.drop(target_col, axis=1)

    # Manejar valores faltantes
    X = handle_missing_values(X)

    # Identificar tipos de columnas
    categorical_cols = ["genero", "estado_civil", "tipo_empleo", "proposito_prestamo"]
    numeric_cols = ["edad", "num_dependientes", "antiguedad_empleo", "ingreso_anual",
                    "score_crediticio", "anos_historial", "default_previo",
                    "num_cuentas_previas", "monto_solicitado", "plazo_meses",
                    "tasa_interes", "ratio_deuda_ingreso", "num_cuentas_activas",
                    "utilization_credito"]

    # Filtrar columnas que existen en el DataFrame
    categorical_cols = [c for c in categorical_cols if c in X.columns]
    numeric_cols = [c for c in numeric_cols if c in X.columns]

    # Encoding de categoricas
    X, encoders = encode_categorical_features(X, categorical_cols, fit_encoders=fit, encoders=encoders)

    # Division train/test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    # Escalado de numericas (solo las que quedan en el DataFrame)
    numeric_cols_final = [c for c in numeric_cols if c in X_train.columns]
    X_train, scaler = scale_features(X_train, numeric_cols_final, fit_scaler=fit, scaler=scaler)
    X_test, _ = scale_features(X_test, numeric_cols_final, fit_scaler=False, scaler=scaler)

    return X_train, X_test, y_train, y_test, encoders, scaler


def get_feature_names(X_train: pd.DataFrame) -> List[str]:
    """
    Obtiene los nombres de las features del modelo.

    Args:
        X_train: DataFrame de entrenamiento

    Returns:
        Lista de nombres de features
    """
    return X_train.columns.tolist()


def get_preprocessing_info() -> Dict:
    """
    Retorna informacion sobre las transformaciones de preprocesamiento.

    Returns:
        Diccionario con info de preprocesamiento
    """
    return {
        "categorical_columns": ["genero", "estado_civil", "tipo_empleo", "proposito_prestamo"],
        "numeric_columns": ["edad", "num_dependientes", "antiguedad_empleo", "ingreso_anual",
                           "score_crediticio", "anos_historial", "default_previo",
                           "num_cuentas_previas", "monto_solicitado", "plazo_meses",
                           "tasa_interes", "ratio_deuda_ingreso", "num_cuentas_activas",
                           "utilization_credito"],
        "target_column": "default",
        "encoding_method": "One-Hot Encoding",
        "scaling_method": "StandardScaler"
    }
