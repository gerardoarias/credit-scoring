"""
Script Principal - Sistema de Credit Scoring
Ejecuta el pipeline completo: datos -> modelo -> scorecard -> explicaciones
"""

import sys
from pathlib import Path

# Agregar directorio src al path
sys.path.insert(0, str(Path(__file__).parent / "src"))

import pandas as pd
import numpy as np
from data.generate_data import generate_client_data, save_data
from src.preprocessing import preprocess_data, get_feature_names, get_preprocessing_info
from src.model import (
    train_model, evaluate_model, get_model_coefficients,
    save_model, print_evaluation_summary
)
from src.scoring import (
    calculate_credit_score, score_single_client,
    print_score_summary, get_score_distribution
)
from src.explainability import (
    explain_prediction, feature_importance,
    print_explanation_summary, explain_text
)
from src.scorecard import (
    create_simple_scorecard, print_scorecard,
    generate_scorecard_report, export_scorecard_to_excel
)


def run_pipeline(n_samples: int = 5000, random_state: int = 42):
    """
    Ejecuta el pipeline completo de credit scoring.

    Args:
        n_samples: Numero de registros a generar
        random_state: Semilla para reproducibilidad
    """
    print("=" * 70)
    print("SISTEMA DE CREDIT SCORING - PIPELINE COMPLETO")
    print("=" * 70)

    # =========================================================================
    # PASO 1: Generar datos ficticios
    # =========================================================================
    print("\n[1/7] Generando datos ficticios...")
    df = generate_client_data(n_samples=n_samples, random_state=random_state)
    save_data(df, "data/clientes_ficticios.csv")
    print(f"   Dataset generado: {df.shape[0]} registros, {df.shape[1]} variables")

    # =========================================================================
    # PASO 2: Preprocesar datos
    # =========================================================================
    print("\n[2/7] Preprocesando datos...")
    preprocessing_info = get_preprocessing_info()
    print(f"   Variables categoricas: {preprocessing_info['categorical_columns']}")
    print(f"   Variables numericas: {preprocessing_info['numeric_columns']}")

    X_train, X_test, y_train, y_test, encoders, scaler = preprocess_data(
        df, target_col="default", test_size=0.2, random_state=random_state
    )

    feature_names = get_feature_names(X_train)
    print(f"   Features finales: {len(feature_names)}")
    print(f"   Train: {X_train.shape[0]} registros")
    print(f"   Test: {X_test.shape[0]} registros")

    # =========================================================================
    # PASO 3: Entrenar modelo
    # =========================================================================
    print("\n[3/7] Entrenando modelo de Regresion Logistica...")
    model = train_model(X_train, y_train, C=1.0, max_iter=1000)
    print("   Modelo entrenado exitosamente")

    # =========================================================================
    # PASO 4: Evaluar modelo
    # =========================================================================
    print("\n[4/7] Evaluando modelo...")
    metrics = evaluate_model(model, X_test, y_test, threshold=0.5)
    print_evaluation_summary(metrics)

    # =========================================================================
    # PASO 5: Calcular scores
    # =========================================================================
    print("\n[5/7] Calculando scores crediticios...")
    scores_df = calculate_credit_score(model, X_test)
    print_score_summary(scores_df)

    # Ejemplo: Score para un cliente individual
    print("\nEjemplo - Score para cliente individual:")
    client_data = X_test.iloc[0]
    client_score = score_single_client(client_data, model, feature_names, scaler, encoders)
    print(f"   Probabilidad Default: {client_score['probabilidad_default']:.2%}")
    print(f"   Score Crediticio: {client_score['score_crediticio']}")
    print(f"   Categoria: {client_score['categoria_riesgo']}")
    print(f"   Decision: {client_score['decision']}")

    # =========================================================================
    # PASO 6: Explicabilidad con SHAP
    # =========================================================================
    print("\n[6/7] Generando explicaciones SHAP...")
    explanation = explain_prediction(
        model, X_test.iloc[0], X_test, feature_names, client_index=0
    )
    print("\nExplicacion del primer cliente:")
    print(explain_text(explanation, top_n=5))

    # Importancia global de features
    importance_df = feature_importance(model, X_test, feature_names, top_n=10)
    print("\nTop 10 Variables Mas Importantes:")
    print(importance_df.to_string(index=False))

    # =========================================================================
    # PASO 7: Generar Scorecard
    # =========================================================================
    print("\n[7/7] Generando Scorecard...")
    scorecard_df = create_simple_scorecard(model, feature_names)
    print_scorecard(scorecard_df)

    # Guardar scorecard
    export_scorecard_to_excel(scorecard_df, "models/scorecard.xlsx")

    # Generar reporte
    report = generate_scorecard_report(model, feature_names, "models/scorecard_report.txt")

    # =========================================================================
    # GUARDAR MODELO
    # =========================================================================
    print("\n" + "=" * 70)
    print("GUARDANDO MODELO Y COMPONENTES...")
    print("=" * 70)
    save_model(model, scaler, encoders, feature_names, "models")

    # =========================================================================
    # RESUMEN FINAL
    # =========================================================================
    print("\n" + "=" * 70)
    print("PIPELINE COMPLETADO EXITOSAMENTE")
    print("=" * 70)

    print("\nArchivos generados:")
    print("  - data/clientes_ficticios.csv")
    print("  - models/modelo_credit_scoring.pkl")
    print("  - models/scaler.pkl")
    print("  - models/encoders.pkl")
    print("  - models/feature_names.pkl")
    print("  - models/scorecard.xlsx")
    print("  - models/scorecard_report.txt")

    print("\nMetricas clave:")
    print(f"  - AUC-ROC: {metrics['auc_roc']:.4f}")
    print(f"  - Gini: {metrics['gini']:.4f}")
    print(f"  - KS: {metrics['ks_statistic']:.4f}")
    print(f"  - Precision: {metrics['precision']:.4f}")
    print(f"  - Recall: {metrics['recall']:.4f}")

    return {
        "model": model,
        "metrics": metrics,
        "scores_df": scores_df,
        "scorecard_df": scorecard_df,
        "feature_names": feature_names,
        "encoders": encoders,
        "scaler": scaler
    }


if __name__ == "__main__":
    # Ejecutar pipeline completo
    results = run_pipeline(n_samples=5000, random_state=42)

    print("\n" + "=" * 70)
    print("PARA USAR EL SISTEMA:")
    print("=" * 70)
    print("""
    1. Cargar datos: pd.read_csv('data/clientes_ficticios.csv')
    2. Preprocesar: preprocess_data(df)
    3. Cargar modelo: load_model('models')
    4. Calcular scores: calculate_credit_score(model, X)
    5. Explicar predicciones: explain_prediction(model, client_data, X)
    """)
