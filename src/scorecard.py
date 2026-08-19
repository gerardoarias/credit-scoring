"""
Modulo de Scorecard para Credit Scoring
Convierte modelo de Regresion Logistica a tabla tipo scorecard bancario
"""

import pandas as pd
import numpy as np
from typing import Dict, Tuple


# ============================================================================
# CONFIGURACION DEL SCORECARD
# ============================================================================

SCORECARD_CONFIG = {
    "min_score": 300,
    "max_score": 850,
    "pdo": 20,              # Points to Double Odds
    "base_score": 600,      # Score base (50% odds)
    "base_odds": 50,        # Odds base (1:50)
    "offset": 600,          # Offset para centrar scores
    "factor": 20 / np.log(2)  # Factor de escalado
}


def create_scorecard_table(
    model,
    feature_names: list,
    scaler=None,
    bins: int = 10
) -> pd.DataFrame:
    """
    Crea una tabla scorecard completa.

    Args:
        model: Modelo entrenado
        feature_names: Nombres de features
        scaler: Scaler usado para normalizar
        bins: Numero de bins para discretizar

    Returns:
        DataFrame con la tabla scorecard
    """
    # Obtener coeficientes
    coefficients = model.coef_[0]
    intercept = model.intercept_[0]

    # Calcular puntos por feature
    factor = SCORECARD_CONFIG["factor"]
    pdo = SCORECARD_CONFIG["pdo"]
    offset = SCORECARD_CONFIG["offset"]

    # Crear tabla de scorecard
    scorecard_rows = []

    for i, (feature, coef) in enumerate(zip(feature_names, coefficients)):
        # Puntos totales para esta feature
        score_points = round(-coef * factor)

        # Para variables continuas, crear rangos
        if "scaled" in feature or feature in ["edad", "ingreso_anual", "score_crediticio",
                                                "antiguedad_empleo", "monto_solicitado",
                                                "tasa_interes", "ratio_deuda_ingreso",
                                                "utilization_credito"]:
            # Crear bins para variables continuas
            for bin_idx in range(bins):
                bin_points = round(score_points / bins)
                scorecard_rows.append({
                    "Variable": feature,
                    "Bin": f"Rango {bin_idx + 1}",
                    "Coeficiente": coef / bins,
                    "Puntos": bin_points,
                    "Rango": f"[{bin_idx * 10:.0f}%, {(bin_idx + 1) * 10:.0f}%]"
                })
        else:
            # Para variables categoricas (dummy encoded)
            scorecard_rows.append({
                "Variable": feature,
                "Bin": "Presente",
                "Coeficiente": coef,
                "Puntos": score_points,
                "Rango": "1"
            })

    # Agregar intercepto
    intercept_points = round(-intercept * factor + offset)
    scorecard_rows.append({
        "Variable": "INTERCEPTO",
        "Bin": "-",
        "Coeficiente": intercept,
        "Puntos": intercept_points,
        "Rango": "-"
    })

    scorecard_df = pd.DataFrame(scorecard_rows)

    return scorecard_df


def create_simple_scorecard(
    model,
    feature_names: list
) -> pd.DataFrame:
    """
    Crea una version simplificada del scorecard.

    Args:
        model: Modelo entrenado
        feature_names: Nombres de features

    Returns:
        DataFrame con scorecard simplificado
    """
    # Obtener coeficientes
    coefficients = model.coef_[0]
    intercept = model.intercept_[0]

    factor = SCORECARD_CONFIG["factor"]
    offset = SCORECARD_CONFIG["offset"]

    # Crear scorecard simplificado
    rows = []

    # Agregar cada feature con sus puntos
    for feature, coef in zip(feature_names, coefficients):
        points = round(-coef * factor)
        direction = "Positivo" if points > 0 else "Negativo"

        rows.append({
            "Variable": feature,
            "Coeficiente": round(coef, 4),
            "Puntos": points,
            "Direccion": direction
        })

    # Agregar intercepto
    intercept_points = round(-intercept * factor + offset)
    rows.append({
        "Variable": "BASE_SCORE",
        "Coeficiente": round(intercept, 4),
        "Puntos": intercept_points,
        "Direccion": "Base"
    })

    scorecard_df = pd.DataFrame(rows)
    scorecard_df = scorecard_df.sort_values("Puntos", ascending=False)

    return scorecard_df


def calculate_score_from_scorecard(
    client_data: pd.Series,
    scorecard_df: pd.DataFrame,
    feature_names: list
) -> Dict:
    """
    Calcula el score usando la tabla scorecard.

    Args:
        client_data: Datos del cliente
        scorecard_df: Tabla scorecard
        feature_names: Nombres de features

    Returns:
        Diccionario con score y desglose
    """
    total_points = 0
    breakdown = []

    # Obtener puntos base
    base_row = scorecard_df[scorecard_df["Variable"] == "BASE_SCORE"]
    if not base_row.empty:
        base_points = base_row["Puntos"].values[0]
        total_points += base_points
        breakdown.append({"variable": "BASE", "puntos": base_points})

    # Calcular puntos por feature
    for feature in feature_names:
        if feature in client_data.index and feature in scorecard_df["Variable"].values:
            feature_value = client_data[feature]
            feature_row = scorecard_df[scorecard_df["Variable"] == feature]

            if not feature_row.empty:
                points = feature_row["Puntos"].values[0]

                # Para variables binarias, solo sumar si esta presente
                if feature_value > 0:
                    total_points += points
                    breakdown.append({
                        "variable": feature,
                        "valor": feature_value,
                        "puntos": points
                    })

    # Limitar score al rango valido
    min_score = SCORECARD_CONFIG["min_score"]
    max_score = SCORECARD_CONFIG["max_score"]
    final_score = int(np.clip(total_points, min_score, max_score))

    return {
        "score": final_score,
        "total_points": total_points,
        "breakdown": breakdown,
        "n_features_used": len(breakdown) - 1  # Excluir BASE
    }


def print_scorecard(scorecard_df: pd.DataFrame) -> None:
    """
    Imprime la tabla scorecard formateada.

    Args:
        scorecard_df: DataFrame con scorecard
    """
    print("\n" + "=" * 70)
    print("TABELA SCORECARD - CREDIT SCORING")
    print("=" * 70)

    print("\nVariables y sus Puntos:")
    print("-" * 70)
    print(f"{'Variable':<30} {'Coeficiente':>12} {'Puntos':>8} {'Direccion':<10}")
    print("-" * 70)

    for _, row in scorecard_df.iterrows():
        print(f"{row['Variable']:<30} {row['Coeficiente']:>12.4f} {row['Puntos']:>8} {row['Direccion']:<10}")

    print("-" * 70)

    # Total de puntos
    total = scorecard_df[scorecard_df["Variable"] != "BASE_SCORE"]["Puntos"].sum()
    base = scorecard_df[scorecard_df["Variable"] == "BASE_SCORE"]["Puntos"].values[0]
    print(f"{'BASE SCORE':<30} {'':>12} {base:>8}")
    print(f"{'TOTAL PUNTOS POSIBLES':<30} {'':>12} {total:>8}")
    print(f"{'SCORE MINIMO':<30} {'':>12} {SCORECARD_CONFIG['min_score']:>8}")
    print(f"{'SCORE MAXIMO':<30} {'':>12} {SCORECARD_CONFIG['max_score']:>8}")


def export_scorecard_to_excel(
    scorecard_df: pd.DataFrame,
    output_path: str = "models/scorecard.xlsx"
) -> None:
    """
    Exporta el scorecard a un archivo Excel.

    Args:
        scorecard_df: DataFrame con scorecard
        output_path: Ruta de salida
    """
    with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
        # Hoja principal
        scorecard_df.to_excel(writer, sheet_name="Scorecard", index=False)

        # Hoja de configuracion
        config_df = pd.DataFrame({
            "Parametro": list(SCORECARD_CONFIG.keys()),
            "Valor": list(SCORECARD_CONFIG.values())
        })
        config_df.to_excel(writer, sheet_name="Configuracion", index=False)

    print(f"Scorecard exportado a: {output_path}")


def generate_scorecard_report(
    model,
    feature_names: list,
    output_path: str = "models/scorecard_report.txt"
) -> str:
    """
    Genera un reporte completo del scorecard.

    Args:
        model: Modelo entrenado
        feature_names: Nombres de features
        output_path: Ruta para guardar reporte

    Returns:
        String con reporte
    """
    # Crear scorecard
    scorecard_df = create_simple_scorecard(model, feature_names)

    # Generar reporte
    report = []
    report.append("=" * 70)
    report.append("REPORTE SCORECARD - CREDIT SCORING")
    report.append("=" * 70)
    report.append("")
    report.append("Configuracion:")
    report.append(f"  Score Minimo: {SCORECARD_CONFIG['min_score']}")
    report.append(f"  Score Maximo: {SCORECARD_CONFIG['max_score']}")
    report.append(f"  PDO (Points to Double Odds): {SCORECARD_CONFIG['pdo']}")
    report.append(f"  Base Score: {SCORECARD_CONFIG['base_score']}")
    report.append("")
    report.append("Variables del Modelo:")
    report.append("-" * 70)
    report.append(f"{'Variable':<30} {'Coeficiente':>12} {'Puntos':>8} {'Efecto':<10}")
    report.append("-" * 70)

    for _, row in scorecard_df.iterrows():
        effect = "MAYOR" if row["Puntos"] > 0 else "MENOR"
        report.append(f"{row['Variable']:<30} {row['Coeficiente']:>12.4f} {row['Puntos']:>8} {effect:<10}")

    report.append("-" * 70)

    # Guardar reporte
    report_text = "\n".join(report)

    with open(output_path, "w") as f:
        f.write(report_text)

    print(f"Reporte guardado en: {output_path}")

    return report_text
