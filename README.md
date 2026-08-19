# Construcción de un sistema de Credit Scoring

Sistema completo de calificación crediticia basado en una regresión logística con explicabilidad SHAP.

## Estructura del Proyecto

```
credit_scoring/
├── data/
│   ├── generate_data.py        # Generador de datos ficticios
│   └── clientes_ficticios.csv  # Dataset generado
├── src/
│   ├── __init__.py
│   ├── preprocessing.py        # Limpieza y transformación
│   ├── model.py                # Entrenamiento del modelo
│   ├── scoring.py              # Cálculo de score
│   ├── explainability.py       # Explicaciones SHAP
│   └── scorecard.py            # Exportación a scorecard
├── notebooks/
│   └── dashboard.ipynb         # Visualizaciones
├── models/
│   └── modelo_credit_scoring.pkl
├── requirements.txt
└── main.py                     # Script principal
```

## Instalación

1. Instalar dependencias:
```bash
pip install -r requirements.txt
```

## Uso

### 1. Generar datos ficticios
```bash
python data/generate_data.py
```

### 2. Ejecutar pipeline completo
```bash
python main.py
```

### 3. Abrir dashboard visual
```bash
jupyter notebook notebooks/dashboard.ipynb
```

## Variables del Modelo

| Categoría | Variables |
|-----------|-----------|
| Demográficos | edad, genero, estado_civil, num_dependientes |
| Laboral | tipo_empleo, antiguedad_empleo, ingreso_anual |
| Historial Crediticio | score_crediticio, anos_historial, default_previo, num_cuentas_previas |
| Solicitud Credito | proposito_prestamo, monto_solicitado, plazo_meses, tasa_interes |
| Endeudamiento | ratio_deuda_ingreso, num_cuentas_activas, utilization_credito |

## Score Crediticio

- Rango: 300 - 850
- Categorías:
  - Excelente: 750+
  - Bueno: 700-749
  - Regular: 650-699
  - Aceptable: 600-649
  - Riesgoso: <600

## Métricas del Modelo

- **AUC-ROC**: Área bajo la curva ROC
- **Gini**: Coeficiente de Gini (2 * AUC - 1)
- **KS**: Estadística Kolmogorov-Smirnov
- **Precision**: Exactitud en predicciones positivas
- **Recall**: Sensibilidad para detectar defaults

## Componentes

### 1. Generador de Datos
- 5,000 registros ficticios
- Variables correlacionadas lógicamente
- Tasa de default realista (~15-20%)

### 2. Preprocesamiento
- Manejo de valores faltantes
- One-Hot Encoding para categoricas
- StandardScaler para numericas

### 3. Modelo
- Regresión Logística con regularización L2
- Class weight balanceado

### 4. Scorecard
- Tabla tipo scorecard bancario
- Exportable a Excel

### 5. Explicabilidad
- SHAP values para cada predicción
- Feature importance global

## Archivos Generados

- `models/modelo_credit_scoring.pkl`: Modelo entrenado
- `models/scaler.pkl`: Scaler para preprocesamiento
- `models/encoders.pkl`: Encoders para variables categóricas
- `models/feature_names.pkl`: Nombres de features
- `models/scorecard.xlsx`: Scorecard en Excel
- `models/scorecard_report.txt`: Reporte del scorecard
