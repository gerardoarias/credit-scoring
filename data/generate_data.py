"""
Generador de datos ficticios para Credit Scoring
Crea 5,000 registros de clientes con variables realistas
"""

import pandas as pd
import numpy as np
from pathlib import Path


def generate_client_data(n_samples: int = 5000, random_state: int = 42) -> pd.DataFrame:
    """
    Genera dataset ficticio de clientes para credit scoring.

    Args:
        n_samples: Numero de registros a generar
        random_state: Semilla para reproducibilidad

    Returns:
        DataFrame con datos de clientes
    """
    np.random.seed(random_state)

    # ============================================================================
    # 1. VARIABLES DEMOGRAFICAS
    # ============================================================================

    # Edad: distribucion realista (18-70 anos, sesgada hacia jovenes)
    edad = np.random.beta(2, 5, n_samples) * 52 + 18
    edad = np.round(edad).astype(int)

    # Genero: 55% masculino, 45% femenino
    genero = np.random.choice(["M", "F"], n_samples, p=[0.55, 0.45])

    # Estado civil
    estado_civil = np.random.choice(
        ["Soltero", "Casado", "Divorciado", "Viudo"],
        n_samples,
        p=[0.40, 0.35, 0.15, 0.10]
    )

    # Numero de dependientes (0-5)
    num_dependientes = np.random.poisson(1.5, n_samples)
    num_dependientes = np.clip(num_dependientes, 0, 5)

    # ============================================================================
    # 2. VARIABLES LABORALES
    # ============================================================================

    # Tipo de empleo
    tipo_empleo = np.random.choice(
        ["Empleado", "Independiente", "Empresario", "Desempleado", "Jubilado"],
        n_samples,
        p=[0.45, 0.20, 0.10, 0.10, 0.15]
    )

    # Antiguedad en empleo (anos)
    antiguedad_empleo = np.where(
        tipo_empleo == "Desempleado",
        0,
        np.random.exponential(5, n_samples)
    )
    antiguedad_empleo = np.clip(np.round(antiguedad_empleo), 0, 40).astype(int)

    # Ingreso anual (correlacionado con tipo de empleo y edad)
    base_ingreso = np.where(
        tipo_empleo == "Empresario", 60000,
        np.where(tipo_empleo == "Empleado", 35000,
                 np.where(tipo_empleo == "Independiente", 30000,
                          np.where(tipo_empleo == "Jubilado", 25000, 15000)))
    )
    ingreso_anual = base_ingreso + (edad - 18) * 800 + np.random.normal(0, 12000, n_samples)
    ingreso_anual = np.clip(ingreso_anual, 8000, 500000)
    ingreso_anual = np.round(ingreso_anual, 2)

    # ============================================================================
    # 3. VARIABLES DE HISTORIAL CREDITICIO
    # ============================================================================

    # Score crediticio base (300-850, correlacionado con ingreso y edad)
    score_base = 500 + (ingreso_anual / 1000) * 2 + edad * 0.5 + antiguedad_empleo * 1.5
    score_base += np.random.normal(0, 50, n_samples)
    score_crediticio = np.clip(np.round(score_base), 300, 850).astype(int)

    # Anos de historial crediticio
    anos_historial = np.clip(edad - 18 - np.random.randint(0, 10, n_samples), 0, 50)

    # Default previo (correlacionado con score bajo)
    prob_default_previo = 1 / (1 + np.exp((score_crediticio - 580) / 40))
    default_previo = np.random.binomial(1, prob_default_previo)

    # Numero de cuentas previas
    num_cuentas_previas = np.random.poisson(3, n_samples) + default_previo * 2
    num_cuentas_previas = np.clip(num_cuentas_previas, 0, 15)

    # ============================================================================
    # 4. VARIABLES DE SOLICITUD DE CREDITO
    # ============================================================================

    # Proposito del prestamo
    proposito_prestamo = np.random.choice(
        ["Personal", "Educacion", "Vivienda", "Negocio", "Salud", "Consolidacion"],
        n_samples,
        p=[0.25, 0.15, 0.20, 0.15, 0.10, 0.15]
    )

    # Monto solicitado (correlacionado con ingreso)
    monto_base = ingreso_anual * np.random.uniform(0.1, 0.5, n_samples)
    monto_solicitado = monto_base + np.random.normal(0, 3000, n_samples)
    monto_solicitado = np.clip(monto_solicitado, 500, 100000)
    monto_solicitado = np.round(monto_solicitado, 2)

    # Plazo en meses
    plazo_meses = np.random.choice([12, 24, 36, 48, 60], n_samples, p=[0.20, 0.25, 0.30, 0.15, 0.10])

    # Tasa de interes (correlacionada con score y monto)
    tasa_base = 25 - (score_crediticio - 300) / 30
    tasa_interes = tasa_base + np.random.normal(0, 3, n_samples)
    tasa_interes = np.clip(tasa_interes, 5, 35)
    tasa_interes = np.round(tasa_interes, 2)

    # ============================================================================
    # 5. VARIABLES DE ENDEUDAMIENTO
    # ============================================================================

    # Ratio deuda/ingreso
    deuda_mensual = monto_solicitado / plazo_meses
    ingreso_mensual = ingreso_anual / 12
    ratio_deuda_ingreso = deuda_mensual / ingreso_mensual
    ratio_deuda_ingreso = np.clip(ratio_deuda_ingreso, 0, 1.5)
    ratio_deuda_ingreso = np.round(ratio_deuda_ingreso, 4)

    # Numero de cuentas activas
    num_cuentas_activas = np.random.poisson(2, n_samples) + num_cuentas_previas
    num_cuentas_activas = np.clip(num_cuentas_activas, 0, 12)

    # Utilizacion de credito (0-1)
    utilization_credito = np.random.beta(2, 5, n_samples)
    utilization_credito = np.clip(utilization_credito + default_previo * 0.2, 0, 1)
    utilization_credito = np.round(utilization_credito, 4)

    # ============================================================================
    # 6. VARIABLE TARGET: DEFAULT
    # ============================================================================

    # Probabilidad de default basada en variables relevantes
    logit_default = (
        -2.0
        + 0.00005 * (600 - score_crediticio)
        + 0.3 * default_previo
        + 0.8 * ratio_deuda_ingreso
        - 0.01 * (ingreso_anual / 10000)
        - 0.02 * antiguedad_empleo
        + 0.5 * (tipo_empleo == "Desempleado")
        + 0.2 * (tipo_empleo == "Independiente")
        + np.random.normal(0, 0.3, n_samples)
    )

    prob_default = 1 / (1 + np.exp(-logit_default))
    default = np.random.binomial(1, prob_default)

    # ============================================================================
    # 7. CREAR DATAFRAME
    # ============================================================================

    data = {
        # Demograficos
        "edad": edad,
        "genero": genero,
        "estado_civil": estado_civil,
        "num_dependientes": num_dependientes,

        # Laboral
        "tipo_empleo": tipo_empleo,
        "antiguedad_empleo": antiguedad_empleo,
        "ingreso_anual": ingreso_anual,

        # Historial crediticio
        "score_crediticio": score_crediticio,
        "anos_historial": anos_historial,
        "default_previo": default_previo,
        "num_cuentas_previas": num_cuentas_previas,

        # Solicitud credito
        "proposito_prestamo": proposito_prestamo,
        "monto_solicitado": monto_solicitado,
        "plazo_meses": plazo_meses,
        "tasa_interes": tasa_interes,

        # Endeudamiento
        "ratio_deuda_ingreso": ratio_deuda_ingreso,
        "num_cuentas_activas": num_cuentas_activas,
        "utilization_credito": utilization_credito,

        # Target
        "default": default
    }

    df = pd.DataFrame(data)

    # Agregar valores faltantes realistas (~5% en variables seleccionadas)
    columns_with_nulls = ["ingreso_anual", "antiguedad_empleo", "score_crediticio"]
    for col in columns_with_nulls:
        mask = np.random.random(n_samples) < 0.05
        df.loc[mask, col] = np.nan

    return df


def save_data(df: pd.DataFrame, output_path: str = "data/clientes_ficticios.csv") -> None:
    """Guarda el DataFrame en un archivo CSV."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    print(f"Datos guardados en: {path}")
    print(f"Registros: {len(df)}")
    print(f"Variables: {len(df.columns)}")
    print(f"\nDistribucion del target:")
    print(df["default"].value_counts(normalize=True).round(4))


if __name__ == "__main__":
    print("Generando datos ficticios de clientes...")
    print("=" * 60)

    df = generate_client_data(n_samples=5000)
    save_data(df)

    print("\n" + "=" * 60)
    print("Primeras 5 filas:")
    print(df.head())
    print("\nEstadisticas descriptivas:")
    print(df.describe().round(2))
