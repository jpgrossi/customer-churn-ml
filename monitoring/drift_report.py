import os

import pandas as pd
from evidently import ColumnMapping
from evidently.metric_preset import DataDriftPreset
from evidently.report import Report

from src.config import ID_COL, TARGET, NUMERIC_FEATURES, CATEGORICAL_FEATURES

RUTA_REFERENCIA = "data/raw/customer_churn_historical.csv"
RUTA_ACTUAL = "data/production/customer_churn_current.csv"
RUTA_REPORTE = "reports/drift_report.html"


def cargar_datos():
    referencia = pd.read_csv(RUTA_REFERENCIA)
    actual = pd.read_csv(RUTA_ACTUAL)

    # Se sacan el identificador y el target (produccion no tiene Churn)
    referencia = referencia.drop(columns=[ID_COL, TARGET])
    actual = actual.drop(columns=[ID_COL])
    return referencia, actual


def generar_reporte(referencia, actual):
    mapeo = ColumnMapping(
        numerical_features=NUMERIC_FEATURES,
        categorical_features=CATEGORICAL_FEATURES
    )
    reporte = Report(metrics=[DataDriftPreset()])
    reporte.run(reference_data=referencia, current_data=actual, column_mapping=mapeo)

    os.makedirs("reports", exist_ok=True)
    reporte.save_html(RUTA_REPORTE)
    return reporte.as_dict()


def mostrar_resumen(resultado):
    tabla = resultado["metrics"][1]["result"]
    print("Variables analizadas:", tabla["number_of_columns"])
    print("Variables con drift:", tabla["number_of_drifted_columns"])
    print("Proporcion con drift:", round(tabla["share_of_drifted_columns"], 3))
    print("Drift del dataset:", tabla["dataset_drift"])
    print()

    filas = []
    for columna in tabla["drift_by_columns"].values():
        filas.append({
            "variable": columna["column_name"],
            "test": columna["stattest_name"],
            "score": round(columna["drift_score"], 4),
            "drift": columna["drift_detected"]
        })
    resumen = pd.DataFrame(filas).sort_values("drift", ascending=False)
    print(resumen.to_string(index=False))

    variables_con_drift = []
    for fila in filas:
        if fila["drift"]:
            variables_con_drift.append(fila["variable"])
    return variables_con_drift


def comparar_variable(referencia, actual, columna):
    print()
    print("Variable:", columna)
    if columna in NUMERIC_FEATURES:
        print("  Media referencia:", round(referencia[columna].mean(), 2), "- media actual:", round(actual[columna].mean(), 2))
        print("  Mediana referencia:", round(referencia[columna].median(), 2), "- mediana actual:", round(actual[columna].median(), 2))
    else:
        proporciones = pd.DataFrame({
            "referencia": referencia[columna].value_counts(normalize=True),
            "actual": actual[columna].value_counts(normalize=True)
        })
        proporciones["diferencia"] = proporciones["actual"] - proporciones["referencia"]
        print(proporciones.round(3).to_string())


def main():
    referencia, actual = cargar_datos()
    print("Referencia:", referencia.shape, "- Actual:", actual.shape)

    resultado = generar_reporte(referencia, actual)
    variables_con_drift = mostrar_resumen(resultado)

    # Magnitud del cambio en las variables con drift
    for columna in variables_con_drift:
        comparar_variable(referencia, actual, columna)

    print()
    print("Reporte guardado en:", RUTA_REPORTE)


if __name__ == "__main__":
    main()
