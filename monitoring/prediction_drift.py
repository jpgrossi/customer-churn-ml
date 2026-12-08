import pandas as pd
import mlflow.sklearn
from dotenv import load_dotenv

from src.config import ID_COL, TARGET, MODEL_NAME, MODEL_ALIAS, RISK_THRESHOLD_MEDIUM, RISK_THRESHOLD_HIGH

RUTA_REFERENCIA = "data/raw/customer_churn_historical.csv"
RUTA_ACTUAL = "data/production/customer_churn_current.csv"


def resumir_predicciones(modelo, X):
    indice_yes = list(modelo.classes_).index("Yes")
    proba = modelo.predict_proba(X)[:, indice_yes]
    prediccion = modelo.predict(X)

    nivel = pd.cut(
        proba,
        bins=[0, RISK_THRESHOLD_MEDIUM, RISK_THRESHOLD_HIGH, 1.0001],
        labels=["LOW", "MEDIUM", "HIGH"],
        right=False
    )
    proporcion_niveles = pd.Series(nivel).value_counts(normalize=True)

    return {
        "clientes": len(X),
        "proba_media": round(proba.mean(), 3),
        "pct_predicho_yes": round((prediccion == "Yes").mean(), 3),
        "pct_LOW": round(proporcion_niveles["LOW"], 3),
        "pct_MEDIUM": round(proporcion_niveles["MEDIUM"], 3),
        "pct_HIGH": round(proporcion_niveles["HIGH"], 3)
    }


def main():
    load_dotenv()

    referencia = pd.read_csv(RUTA_REFERENCIA)
    actual = pd.read_csv(RUTA_ACTUAL)
    churn_real = (referencia[TARGET] == "Yes").mean()

    X_referencia = referencia.drop(columns=[ID_COL, TARGET])
    X_actual = actual.drop(columns=[ID_COL])

    modelo = mlflow.sklearn.load_model("models:/" + MODEL_NAME + "@" + MODEL_ALIAS)

    # Comparacion de las predicciones del modelo en ambos datasets
    resumen = pd.DataFrame({
        "historico": resumir_predicciones(modelo, X_referencia),
        "produccion": resumir_predicciones(modelo, X_actual)
    })
    print(resumen)
    print()
    print("Churn real en el historico:", round(churn_real, 3))


if __name__ == "__main__":
    main()
