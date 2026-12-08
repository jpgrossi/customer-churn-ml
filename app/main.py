import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse

from app.inference import predecir
from app.logger import registrar_evento
from app.model_loader import cargar_modelo
from app.schemas import PredictionRequest, PredictionResponse
from src.config import APP_VERSION, MODEL_NAME, MODEL_ALIAS

ml = {}


def calcular_milisegundos(inicio):
    return round((time.perf_counter() - inicio) * 1000, 1)


@asynccontextmanager
async def lifespan(app: FastAPI):
    registrar_evento("INFO", "inicio_servicio", {
        "app_version": APP_VERSION,
        "model_name": MODEL_NAME,
        "model_alias": MODEL_ALIAS
    })

    inicio = time.perf_counter()
    try:
        ml["modelo"], ml["version"] = cargar_modelo()
        registrar_evento("INFO", "modelo_cargado", {
            "model_version": ml["version"],
            "load_time_ms": calcular_milisegundos(inicio)
        })
    except Exception as error:
        registrar_evento("ERROR", "error_carga_modelo", {"error": str(error)})
        ml["modelo"] = None
        ml["version"] = None
    yield
    registrar_evento("INFO", "fin_servicio", {})
    ml.clear()


app = FastAPI(title="Churn Prediction API", lifespan=lifespan)


# Registro de cada request: request_id, codigo HTTP y latencia
@app.middleware("http")
async def registrar_request(request: Request, call_next):
    request_id = str(uuid.uuid4())
    request.state.request_id = request_id
    inicio = time.perf_counter()

    try:
        respuesta = await call_next(request)
    except Exception as error:
        registrar_evento("ERROR", "error_interno", {
            "request_id": request_id,
            "method": request.method,
            "path": request.url.path,
            "error": str(error),
            "latency_ms": calcular_milisegundos(inicio)
        })
        return JSONResponse(
            status_code=500,
            content={"detail": "Error interno", "request_id": request_id},
            headers={"X-Request-ID": request_id}
        )

    respuesta.headers["X-Request-ID"] = request_id

    # Los /health correctos no se registran para no llenar el log
    if request.url.path == "/health" and respuesta.status_code == 200:
        return respuesta

    nivel = "INFO"
    if respuesta.status_code >= 500:
        nivel = "ERROR"
    elif respuesta.status_code >= 400:
        nivel = "WARNING"

    registrar_evento(nivel, "request", {
        "request_id": request_id,
        "method": request.method,
        "path": request.url.path,
        "status_code": respuesta.status_code,
        "latency_ms": calcular_milisegundos(inicio),
        "model_version": ml.get("version"),
        "app_version": APP_VERSION
    })
    return respuesta


@app.get("/health")
def health():
    if ml.get("modelo") is None:
        raise HTTPException(status_code=503, detail="Modelo no disponible")
    return {"status": "ok", "model_version": ml["version"], "app_version": APP_VERSION}


@app.post("/predict", response_model=PredictionResponse)
def predict(datos: PredictionRequest, request: Request):
    if ml.get("modelo") is None:
        raise HTTPException(status_code=503, detail="Modelo no disponible")

    inicio = time.perf_counter()
    resultado = predecir(ml["modelo"], datos.model_dump())
    tiempo_inferencia = calcular_milisegundos(inicio)

    resultado["model_version"] = ml["version"]
    resultado["request_id"] = request.state.request_id

    registrar_evento("INFO", "prediccion", {
        "request_id": resultado["request_id"],
        "model_version": resultado["model_version"],
        "prediction": resultado["prediction"],
        "probability": round(resultado["probability"], 4),
        "risk_level": resultado["risk_level"],
        "inference_time_ms": tiempo_inferencia
    })
    return resultado
