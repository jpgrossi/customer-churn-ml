# Customer Churn ML - Proyecto Integrador

Sistema de prediccion de abandono de clientes (churn) para una empresa de telecomunicaciones. Proyecto Integrador de la materia Laboratorio de Mineria de Datos, ISTEA.

## Integrantes del grupo

- Aragusuku Pablo Ariel
- Silva Tobias
- Piedrabuena Giuliana
- Grossi Juan Pablo
- Di Renzo Tomas

## Alcance

- **Entrega 1 (tag `entrega-1`):** proyecto reproducible con Git/GitHub, pipeline de scikit-learn y dataset versionado con DVC/DagsHub. Por indicacion del profesor, MLflow y Model Registry quedaron para la etapa siguiente.
- **Entrega 2 (tag `entrega-2`):** experimentos en MLflow, modelo registrado en Model Registry, API de inferencia con FastAPI/Pydantic y tests con pytest. Por indicacion del profesor, se entrega sin Docker.
- **Entrega final (release `v1.0.2`):** imagen Docker con Compose, CI/CD con GitHub Actions, publicacion en GitHub Container Registry (GHCR), deployment en un servidor Linux, logging estructurado y monitoreo de drift con Evidently.

## Flujo completo

```
git push -> GitHub Actions -> pytest -> docker build -> GHCR -> docker pull (servidor Linux) -> docker compose up -d
```

Cada cambio en `main` se testea y se publica como imagen en GHCR. El servidor no compila nada: descarga la imagen ya testeada y la levanta con Docker Compose. Al arrancar, la API descarga el modelo del Model Registry de DagsHub.

## Verificar el proyecto sin credenciales

Todo lo necesario para revisar y reproducir el proyecto es publico y no requiere cuentas ni tokens:

| Que | Donde |
|---|---|
| Codigo | https://github.com/jpgrossi/customer-churn-ml (release evaluada: `v1.0.2`) |
| Experimentos y Model Registry | https://dagshub.com/jpgrossi/customer-churn-ml.mlflow (experimento `churn-classification`, modelo `CustomerChurnModel`) |
| Imagen Docker | `ghcr.io/jpgrossi/customer-churn-ml:v1.0.2` |
| Reporte de drift | `reports/drift_report.html` (abrir en el navegador) |

Pasos para reproducirlo, despues de clonar, crear el entorno virtual y copiar `.env.example` como `.env` (ver Instalacion):

1. **Datos.** `dvc pull` pide usuario y token de DagsHub. Sin cuenta, los mismos archivos se descargan por link directo (en PowerShell usar `curl.exe`):

```
curl -L -o data/raw/customer_churn_historical.csv https://dagshub.com/jpgrossi/customer-churn-ml/raw/main/data/raw/customer_churn_historical.csv
curl -L -o data/production/customer_churn_current.csv https://dagshub.com/jpgrossi/customer-churn-ml/raw/main/data/production/customer_churn_current.csv
```

Para comprobar que son exactamente los archivos versionados, su md5 tiene que coincidir con el de los archivos `.dvc`: `178571792c566f067e3d16b5fb913026` (historico) y `18ee7405c7a46e2a2a524b1926732557` (produccion).

```
certutil -hashfile data\raw\customer_churn_historical.csv MD5     # Windows
md5sum data/raw/customer_churn_historical.csv                     # Linux
md5 data/raw/customer_churn_historical.csv                        # Mac
```

2. **Tests:** `pytest -v` (21 tests).
3. **Entrenamiento:** poner `MLFLOW_TRACKING_URI=file:./mlruns` en `.env` y correr `python -m src.training.train`. Se obtienen las mismas metricas que en DagsHub (ver "Experimentos").
4. **Drift:** ver "Monitoreo de drift" (`python -m monitoring.drift_report` en el entorno `.venv-drift`).
5. **API:** `docker compose up -d` y abrir http://localhost:8000/docs (ver "Ejecucion local con Docker Compose").

## Problema de negocio

Estimar la probabilidad de que un cliente abandone el servicio (`Churn`: Yes/No) a partir de sus datos de contrato, servicios y facturacion, y devolver un nivel de riesgo (LOW / MEDIUM / HIGH) que pueda usar otro sistema, por ejemplo un CRM o una campana de retencion. El identificador de cliente no se utiliza como variable predictora.

## Dataset

Customer Churn de telecomunicaciones: 7043 clientes, 21 columnas. Variable objetivo `Churn`, con distribucion desbalanceada (73.6% No / 26.4% Yes).

El dataset esta versionado con DVC, con remote configurado en DagsHub. No se encuentra versionado directamente en Git.

## Estructura del proyecto

- `data/raw/` - Dataset historico, versionado con DVC
- `data/production/` - Clientes actuales sin target, para el analisis de drift, versionado con DVC
- `notebooks/` - Exploracion y analisis (EDA)
- `src/config.py` - Constantes: columnas, semillas, nombre del modelo y umbrales de riesgo
- `src/data/` - Carga y particion de datos
- `src/features/` - Pipeline de preprocessing
- `src/training/train.py` - Entrena los 6 modelos y los registra como runs en MLflow
- `src/training/register_model.py` - Registra el modelo elegido en el Model Registry
- `scripts/risk_thresholds.py` - Analisis que justifica los umbrales de riesgo
- `monitoring/drift_report.py` - Reporte de drift con Evidently
- `monitoring/prediction_drift.py` - Comparacion de las predicciones del modelo entre historico y produccion
- `reports/` - Reporte HTML de drift
- `app/` - API de inferencia (FastAPI), con logging en `app/logger.py`
- `tests/` - Tests con pytest
- `Dockerfile` y `.dockerignore` - Imagen de la API
- `compose.yaml` - Levanta la API desde la imagen publicada en GHCR
- `.github/workflows/ci.yml` - Pipeline de CI/CD
- `.env.example` - Plantilla de variables de entorno, sin secretos
- `requirements-api.txt` - Dependencias que necesita la API (las instala la imagen Docker)
- `requirements.txt` - Dependencias del proyecto completo (incluye las de la API, mas DVC y pytest)
- `requirements-drift.txt` - Dependencias del analisis de drift (entorno separado)

## Instalacion

Requisitos: Python 3.12 y Git.

1. Clonar el repositorio:

```
git clone https://github.com/jpgrossi/customer-churn-ml.git
cd customer-churn-ml
```

Importante: clonar en una ruta corta (por ejemplo `C:\Proyectos\customer-churn-ml`), evitando carpetas de OneDrive o rutas muy largas, que pueden superar el limite de ruta de Windows y hacer fallar la instalacion.

2. Crear y activar el entorno virtual:

```
# Windows
py -3.12 -m venv .venv
.venv\Scripts\activate

# Linux / Mac
python3.12 -m venv .venv
source .venv/bin/activate
```

3. Instalar dependencias:

```
pip install -r requirements.txt
```

4. Crear el archivo `.env` a partir de la plantilla (`copy .env.example .env` en Windows, `cp .env.example .env` en Linux/Mac). Para levantar la API y correr los tests alcanza con la plantilla tal cual: el modelo del Model Registry de DagsHub se lee sin credenciales. Usuario y token de DagsHub (Settings > Tokens) solo hacen falta para registrar runs o modelos en DagsHub; en ese caso se completan las lineas comentadas. El archivo `.env` esta en `.gitignore` y nunca se sube al repositorio.

5. Recuperar el dataset con DVC. El remote de DagsHub pide usuario y token de DagsHub para descargar:

```
dvc remote modify origin --local auth basic
dvc remote modify origin --local user <usuario>
dvc remote modify origin --local password <token>
dvc pull
```

Las credenciales se guardan en `.dvc/config.local`, que tampoco se sube al repositorio.

## Exploracion de datos (EDA)

El analisis exploratorio se encuentra en `notebooks/01_eda.ipynb`. Incluye dimensiones del dataset, tipos de datos, valores faltantes (26 nulos en `TotalCharges`), distribucion del target y cardinalidad de las variables categoricas.

## Pipeline de preprocessing

El preprocessing esta implementado con un `ColumnTransformer` de scikit-learn (`src/features/build_pipeline.py`):

- Variables numericas (`tenure`, `MonthlyCharges`, `TotalCharges`): imputacion por mediana + escalado estandar.
- Variables categoricas: imputacion por valor mas frecuente + one-hot encoding con `handle_unknown="ignore"`.

El preprocessing y el modelo se guardan juntos como un unico Pipeline, de modo que el entrenamiento y la API aplican exactamente las mismas transformaciones.

## Experimentos (MLflow)

Los experimentos se registran en el MLflow de DagsHub, experimento `churn-classification`: https://dagshub.com/jpgrossi/customer-churn-ml

El entrenamiento se ejecuta desde consola, sin depender de un notebook:

```
python -m src.training.train
```

Registrar runs en el DagsHub del proyecto requiere usuario y token con permiso de escritura. Para reproducir el entrenamiento sin esos permisos, se puede usar un MLflow local poniendo en `.env` la linea `MLFLOW_TRACKING_URI=file:./mlruns` (la carpeta `mlruns/` esta en `.gitignore`). Verificado: con la misma particion y semilla se obtienen las mismas metricas que en DagsHub (por ejemplo, `logreg_balanced` con recall 0.723 y ROC-AUC 0.812).

Cada run registra parametros, metricas (accuracy, precision, recall, F1, ROC-AUC), la matriz de confusion, el pipeline completo y tags de trazabilidad: `git_sha` (commit del codigo) y `dataset_md5` (version del dataset segun el archivo DVC). Todos los runs usan la misma particion (80/20 estratificada, `random_state=42`), para que la comparacion sea justa.

| Run | Pregunta que responde | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| baseline (Dummy) | Cual es el piso minimo? | 0.000 | 0.000 | 0.000 | 0.500 |
| logreg | Referencia: modelo de la Entrega 1 | 0.664 | 0.452 | 0.538 | 0.812 |
| logreg_balanced | Compensar el desbalance mejora el recall? | 0.481 | **0.723** | 0.578 | **0.812** |
| rf | Referencia con arboles | 0.631 | 0.414 | 0.500 | 0.794 |
| rf_depth8 | Limitar la profundidad mejora? | 0.684 | 0.384 | 0.492 | 0.804 |
| rf_balanced | El balanceo tambien ayuda en arboles? | 0.493 | 0.710 | 0.581 | 0.804 |

Metricas calculadas sobre el conjunto de test, para la clase positiva "Yes" (cliente que abandona).

### Seleccion del modelo

Se prioriza el **Recall** de la clase "Yes" sobre Accuracy o Precision. Un falso negativo (predecir que un cliente se queda cuando en realidad abandona) tiene mayor costo de negocio que un falso positivo: implica perder al cliente sin intentar retenerlo. Un falso positivo solo implica una accion de retencion de mas sobre un cliente que igual se hubiera quedado.

En la Entrega 1 se eligio Logistic Regression, con la limitacion de que su recall (0.452) no detectaba a mas de la mitad de los clientes que abandonan. En esta entrega se ataco ese problema con `class_weight="balanced"`, que hace que el modelo penalice mas los errores sobre la clase minoritaria. El recall sube de 0.45 a 0.72 en regresion logistica y de 0.41 a 0.71 en random forest.

Entre las dos variantes balanceadas, la diferencia es de alrededor de 0.01 en cada metrica. Se elige **logreg_balanced** porque gana en la metrica principal (recall) y en ROC-AUC, y es el modelo mas simple, liviano y explicable.

Costo de la decision: frente al modelo de la Entrega 1, se detectan 72 de cada 100 clientes que abandonan (antes 45), y la precision baja de 0.66 a 0.48.

**Limitacion conocida:** la comparacion usa una unica particion de test. Para confirmar que la diferencia entre los modelos balanceados es estable habria que usar validacion cruzada.

## Model Registry

El modelo elegido esta registrado como **`CustomerChurnModel`, version 1, alias `candidate`**:

```
python -m src.training.register_model
```

La version tiene tags con el nombre del run de origen, `git_sha`, `dataset_md5`, metrica principal y clase positiva, y una descripcion con la justificacion. Desde la version registrada se puede reconstruir el run, el commit y la version de datos que la produjeron. La API carga el modelo por su alias, no por un archivo local.

Nota: el script crea una version nueva cada vez que se ejecuta. Se corre una sola vez por cada decision de registro.

## Niveles de riesgo

| Nivel | Probabilidad de churn | Clientes (test) | Abandono real |
|---|---|---|---|
| LOW | menor a 0.40 | 52% | 9.2% |
| MEDIUM | 0.40 a 0.70 | 26% | 32.2% |
| HIGH | 0.70 o mas | 21% | 61.3% |

Calculado con `python -m scripts.risk_thresholds`. Los umbrales separan grupos con riesgo realmente distinto: un cliente HIGH tiene mas del doble de probabilidad de irse que el promedio del dataset (26.4%), y el nivel forma una lista acotada para priorizar acciones de retencion. Los umbrales estan definidos en `src/config.py`.

`prediction` usa la regla del modelo (probabilidad >= 0.5), mientras que `risk_level` es la traduccion operativa en tres tramos. Por eso un cliente puede ser MEDIUM con `prediction` "No": no llega a ser churn segun el modelo, pero conviene vigilarlo.

## API de inferencia

Levantar la API (con el `.env` configurado, porque al arrancar descarga el modelo desde DagsHub):

```
uvicorn app.main:app --reload
```

Documentacion interactiva (Swagger): http://127.0.0.1:8000/docs

**GET /health** - Indica si el servicio esta listo, que version del modelo tiene cargada y que version de la aplicacion esta corriendo. Responde 503 si el modelo no pudo cargarse.

```json
{"status": "ok", "model_version": "1", "app_version": "v1.0.0"}
```

`app_version` vale `dev` cuando la API corre en local, y el tag de la imagen (`v1.0.0` o `sha-xxxxxxx`) cuando corre en Docker.

**POST /predict** - Recibe las 19 caracteristicas de un cliente y devuelve la prediccion.

Ejemplo de request:

```json
{
  "gender": "Female", "SeniorCitizen": 0, "Partner": "No", "Dependents": "No",
  "tenure": 5, "PhoneService": "Yes", "MultipleLines": "No",
  "InternetService": "Fiber optic", "OnlineSecurity": "No", "OnlineBackup": "No",
  "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "Yes",
  "StreamingMovies": "Yes", "Contract": "Month-to-month", "PaperlessBilling": "Yes",
  "PaymentMethod": "Electronic check", "MonthlyCharges": 95.5, "TotalCharges": 470.0
}
```

Ejemplo de respuesta:

```json
{
  "prediction": "Yes",
  "probability": 0.971,
  "risk_level": "HIGH",
  "model_version": "1",
  "request_id": "d8e7d3d0-b497-459c-97f4-e140472c0817"
}
```

El `request_id` tambien se devuelve en el header `X-Request-ID` de todas las respuestas, incluidos los errores, para poder buscar ese request en los logs.

Validacion con Pydantic: categorias permitidas por columna, `tenure >= 0`, `MonthlyCharges > 0` y `TotalCharges >= 0` (puede venir vacio; el pipeline lo imputa). Un request invalido devuelve **422** indicando el campo y el motivo, sin llegar al modelo.

Estructura de `app/`: `main.py` (rutas HTTP), `schemas.py` (contratos de entrada y salida), `model_loader.py` (carga desde el Registry) e `inference.py` (prediccion y nivel de riesgo, independiente de HTTP). El modelo se carga una sola vez, al arrancar la API.

## Tests

```
pytest -v
```

21 tests en `tests/`:

- `test_inference.py`: carga del modelo, clases conocidas, contrato de la prediccion, `TotalCharges` vacio y bordes de los umbrales de riesgo.
- `test_api.py`: `/health`, `/predict` con un cliente valido, `request_id` unico por pedido, header `X-Request-ID` igual al del body, registro de la prediccion en el log, cinco tipos de valores invalidos y un campo faltante (todos deben devolver 422).

Los tests que usan el modelo lo descargan del Model Registry de DagsHub: necesitan conexion a internet y el `.env` creado a partir de `.env.example` (no hacen falta credenciales).

## Ejecucion local con Docker Compose

Cualquier persona con Docker (Docker Desktop en Windows/Mac o Docker Engine en Linux) puede levantar el servicio sin credenciales, porque la imagen publicada en GHCR es publica y el modelo se lee sin autenticacion:

```
git clone https://github.com/jpgrossi/customer-churn-ml.git
cd customer-churn-ml
cp .env.example .env
docker compose up -d
```

Despues de unos segundos (la API descarga el modelo al arrancar), abrir http://localhost:8000/docs. Para detenerlo: `docker compose down`. Con `IMAGE_TAG=latest` en `.env` se usa la ultima release; se puede fijar una version concreta, por ejemplo `IMAGE_TAG=v1.0.2`.

Para construir la imagen desde el codigo en lugar de descargarla:

```
docker build -t customer-churn-api:local .
docker run --rm -p 8000:8000 --env-file .env customer-churn-api:local
```

## Docker

`Dockerfile`:

- Base `python:3.12-slim`.
- Instala solo `requirements-api.txt` (sin DVC, Jupyter ni pytest), antes de copiar el codigo para aprovechar la cache de capas.
- Copia `app/` y `src/`.
- Corre con un usuario sin permisos de administrador (`appuser`).
- Recibe `APP_VERSION` en el build (el tag de la imagen) y la expone en `/health` y en los logs.
- Arranca `uvicorn` en el puerto 8000.

**El modelo no esta dentro de la imagen.** Al arrancar, la API resuelve el alias `candidate` en el Model Registry de DagsHub y descarga esa version. La misma imagen sirve aunque cambie el modelo, y la version cargada queda registrada.

**La imagen no tiene secretos.** `.dockerignore` excluye `.env`, y las credenciales se pasan en tiempo de ejecucion con `env_file: .env` desde el host.

`compose.yaml` levanta el servicio `api`:

- Imagen `ghcr.io/jpgrossi/customer-churn-ml:${IMAGE_TAG}` (la version se elige en el `.env` del servidor).
- Puerto 8000 publicado en el host.
- `restart: unless-stopped`: si el contenedor se cae o el servidor se reinicia, vuelve a arrancar solo.
- `healthcheck`: cada 30 segundos consulta `/health`; tras 3 fallos el contenedor figura como `unhealthy`.
- Rotacion de logs: maximo 3 archivos de 10 MB.

Para construir la imagen en local (sin GHCR):

```
docker build -t customer-churn-api:local .
```

## CI/CD con GitHub Actions

Workflow en `.github/workflows/ci.yml`. Se ejecuta en cada push a `main`, en cada tag `v*` y en los pull requests a `main`.

| Job | Pasos |
|---|---|
| `tests` | Checkout, Python 3.12, `pip install -r requirements.txt`, `pytest -v` |
| `docker` | Solo si `tests` paso (`needs: tests`). Build de la imagen, login en GHCR y push |

Si un test falla, el job `docker` no se ejecuta y no se publica ninguna imagen.

Tags que se publican en `ghcr.io/jpgrossi/customer-churn-ml`:

| Evento | Tag de la imagen |
|---|---|
| Push a `main` | `sha-` + 7 caracteres del commit (por ejemplo `sha-ae6d11c`) |
| Tag `v1.0.0` | `v1.0.0` y `latest` |
| Pull request | Se construye pero no se publica |

Secretos del repositorio (Settings > Secrets and variables > Actions): `MLFLOW_TRACKING_USERNAME` y `MLFLOW_TRACKING_PASSWORD`, porque los tests descargan el modelo de DagsHub. Para publicar en GHCR se usa el `GITHUB_TOKEN` automatico con permiso `packages: write`.

## Deployment (runbook)

Servidor: maquina virtual Ubuntu Server 26.04 LTS en VirtualBox, con Docker Engine y el plugin de Docker Compose instalados desde el repositorio oficial de Docker. Acceso por SSH. VirtualBox reenvia el puerto 2222 del equipo al 22 de la VM (SSH) y el 8000 al 8000 (API).

### 1. Login en GHCR (una sola vez)

La imagen `ghcr.io/jpgrossi/customer-churn-ml` es publica, por lo que `docker pull` funciona sin login. El login solo hace falta si el paquete se configura como privado. En ese caso, en GitHub se crea un token classic (Settings > Developer settings > Personal access tokens > Tokens (classic)) con un unico permiso, `read:packages`, y en el servidor:

```
docker login ghcr.io -u <usuario_de_github>
```

Pegar el token cuando pide la contrasena. Debe responder `Login Succeeded`.

### 2. Configuracion (una sola vez)

```
git clone https://github.com/jpgrossi/customer-churn-ml.git
cd customer-churn-ml
cp .env.example .env
nano .env
chmod 600 .env
```

En `.env` poner en `IMAGE_TAG` la version a desplegar (por ejemplo `v1.0.2`). Usuario y token de DagsHub son opcionales para el servicio. `chmod 600` deja el archivo legible solo para el usuario.

### 3. Arranque

```
docker compose pull
docker compose up -d
```

`pull` descarga la imagen de GHCR y `up -d` levanta el contenedor en segundo plano. La API tarda unos segundos en descargar el modelo.

### 4. Estado

```
docker compose ps
curl http://localhost:8000/health
```

`docker compose ps` debe mostrar `Up (healthy)`. `/health` debe devolver `status: ok` con la version del modelo y de la aplicacion.

### 5. Logs

```
docker compose logs -f
docker compose logs --tail 50
docker compose logs | grep '"level": "ERROR"'
```

`-f` muestra los logs en vivo (salir con Ctrl+C).

### 6. Detener

```
docker compose stop
docker compose down
```

`stop` detiene el contenedor y `down` ademas lo elimina junto con su red. En ambos casos se vuelve a levantar con `docker compose up -d`.

### 7. Actualizar a una version nueva

```
git pull
nano .env
docker compose pull
docker compose up -d
curl http://localhost:8000/health
```

`git pull` trae cambios en `compose.yaml`, si los hay. En `.env` se cambia `IMAGE_TAG` por la version nueva. `up -d` reemplaza el contenedor por uno con la imagen nueva, y `/health` confirma la version en `app_version`.

**Rollback:** el mismo procedimiento, poniendo en `IMAGE_TAG` la version anterior.

## Logging y observabilidad

La API escribe una linea JSON por evento en la salida estandar, que Docker guarda y muestra con `docker compose logs`. Cada request recibe un `request_id` (UUID), que se devuelve en la respuesta y en el header `X-Request-ID`.

| Evento | Nivel | Campos principales |
|---|---|---|
| `inicio_servicio` | INFO | `app_version`, `model_name`, `model_alias` |
| `modelo_cargado` | INFO | `model_version`, `load_time_ms` |
| `error_carga_modelo` | ERROR | `error` |
| `prediccion` | INFO | `request_id`, `model_version`, `prediction`, `probability`, `risk_level`, `inference_time_ms` |
| `request` | INFO / WARNING (4xx) / ERROR (5xx) | `request_id`, `method`, `path`, `status_code`, `latency_ms`, `model_version`, `app_version` |
| `error_interno` | ERROR | `request_id`, `path`, `error` |

Ejemplo:

```json
{"timestamp": "2026-12-08T20:49:57.653205+00:00", "level": "INFO", "event": "request", "request_id": "29552431-77ca-47f1-87c4-0e3538112c28", "method": "POST", "path": "/predict", "status_code": 200, "latency_ms": 285.9, "model_version": "1", "app_version": "sha-ae6d11c"}
```

No se registran los datos de entrada del cliente, solo el resultado. Los `/health` exitosos tampoco se registran, para que el healthcheck no llene el log.

### Como se detectan los problemas

- **Servicio caido:** `docker compose ps` muestra `unhealthy`, `Restarting` o `Exited`; `/health` responde 503 o no responde; en el log aparece `error_carga_modelo`.
- **Errores HTTP:** lineas `request` con nivel `WARNING` (4xx, por ejemplo datos invalidos) o `ERROR` (5xx). Un aumento de esas lineas indica un problema en los clientes o en el servicio.
- **Aumento de latencia:** se sigue `latency_ms` en los eventos `request`. Si sube la latencia pero `inference_time_ms` no, el problema no esta en el modelo sino en el servidor o la red.

## Trazabilidad

Para cualquier prediccion, el log permite reconstruir de donde salio:

1. Con el `request_id` se encuentra la linea del log, que indica `app_version` y `model_version`.
2. `app_version` es el tag de la imagen. `v1.0.0` corresponde a la release y `sha-xxxxxxx` a un commit; en GitHub Actions esta la ejecucion que testeo ese commit y publico la imagen en GHCR.
3. `model_version` es la version de `CustomerChurnModel` en el Model Registry de DagsHub (alias `candidate`). Esa version apunta al run de MLflow que la entreno (`22a9815163114e4592c049c3b77c0130`), con sus parametros, metricas y los tags `git_sha` y `dataset_md5`, que identifican el codigo y el dataset (versionado con DVC).

## Monitoreo de drift

Se compara el dataset historico (referencia, sin `Churn` ni `customerID`) contra 2500 clientes actuales de produccion (`data/production/customer_churn_current.csv`, versionado con DVC).

Evidently 0.6.7 necesita numpy menor a 2.1 y el proyecto usa numpy 2.5.3 (la version con la que se entreno el modelo). Por eso el reporte de drift corre en un entorno virtual separado, sin tocar las dependencias de la API:

```
python -m venv .venv-drift
.venv-drift\Scripts\activate
pip install -r requirements-drift.txt
python -m monitoring.drift_report
```

(En Linux/Mac, activar con `source .venv-drift/bin/activate`.) Los datos de produccion se descargan con `dvc pull`.

Genera `reports/drift_report.html`. El impacto en las predicciones se mide con el entorno principal, porque necesita cargar el modelo:

```
python -m monitoring.prediction_drift
```

### Resultado

Evidently detecta drift en **11 de 19 variables (58%)** y declara drift del dataset (umbral: 50% de las variables). Usa distancia de Wasserstein normalizada para las numericas y distancia de Jensen-Shannon para las categoricas, con umbral 0.1.

| Variable | Referencia | Produccion | Score |
|---|---|---|---|
| MonthlyCharges (media) | 68.2 | 80.3 | 0.486 |
| tenure (media) | 35.2 meses | 26.2 meses | 0.477 |
| TotalCharges (media) | 2312 | 2044 | 0.170 |
| InternetService = Fiber optic | 44.9% | 58.6% | 0.116 |
| Contract = Month-to-month | 54.1% | 66.5% | 0.106 |
| Contract = Two year | 24.4% | 13.5% | |
| Servicios adicionales (OnlineSecurity, TechSupport, Streaming, etc.) | | | 0.10 a 0.12 |

Sin drift: gender, SeniorCitizen, Partner, Dependents, PhoneService, MultipleLines, PaymentMethod y PaperlessBilling.

### Interpretacion

- Las 11 variables con drift responden a 4 cambios de fondo. Los 6 servicios adicionales cambian sobre todo porque la categoria "No internet service" bajo de 22% a 11.4%, que es el mismo cambio de `InternetService`. `TotalCharges` acompana a `tenure` y `MonthlyCharges`. Los cambios reales son: mas fibra optica, mas contratos mes a mes, clientes mas nuevos y cargos mensuales mas altos.
- Todos van hacia el perfil de mayor riesgo de abandono que se vio en el EDA (contrato mes a mes, fibra, poca antiguedad).
- No hay categorias nuevas y los rangos numericos son casi los mismos que en entrenamiento (`MonthlyCharges` llega a 118.7 contra un maximo historico de 114.4). El modelo puede procesar los datos sin errores; el cambio es de proporciones, no de formato.

### Impacto en el modelo

| | Historico | Produccion |
|---|---|---|
| Probabilidad media de churn | 0.421 | 0.635 |
| Clientes predichos "Yes" | 39.5% | 69.8% |
| Nivel LOW | 51.3% | 22.5% |
| Nivel MEDIUM | 26.7% | 27.1% |
| Nivel HIGH | 22.0% | 50.4% |

En el historico el modelo predice mas "Yes" (39.5%) que el churn real (26.4%) porque usa `class_weight="balanced"` para priorizar el recall. En produccion la proporcion de clientes HIGH se duplica.

### Accion propuesta

No reentrenar por ahora. Los datos de produccion no tienen `Churn`, asi que reentrenar hoy seria volver a usar el historico y daria el mismo modelo. La accion es investigar y medir:

1. **Investigar la causa con el negocio:** si hubo una campana de fibra, un canal nuevo de captacion o cambios de precios, el cambio en la cartera es real y es esperable que el modelo prediga mas abandono. En ese caso no es un error del modelo sino una alerta para el negocio.
2. **Medir la performance cuando haya etiquetas:** cuando se sepa que clientes de este grupo abandonaron, calcular recall y precision y compararlos con los de validacion (0.723 y 0.481). Si el recall cae, reentrenar incluyendo los datos nuevos.
3. **Revisar el uso de los niveles de riesgo:** con el 50% de los clientes en HIGH, el nivel deja de servir para priorizar si el equipo de retencion no puede contactar a todos. Revisar los umbrales con el equipo de retencion.

## Decisiones tecnicas

- **MLflow 2 (2.22.5) en lugar de MLflow 3:** MLflow 3 guarda los modelos en una seccion nueva ("logged models") que el servidor de DagsHub no maneja, y el Model Registry no encontraba el modelo dentro del run. Con MLflow 2 el modelo se guarda dentro del run y el registro funciona.
- **Python 3.12:** version estable, compatible con todas las dependencias.
- **requirements.txt con dependencias directas:** solo los paquetes que usa el proyecto, con versiones fijas. Se quitaron paquetes exclusivos de Windows, para que la instalacion funcione tambien en Linux/Docker. Verificado instalando en un entorno limpio y corriendo los tests.
- **requirements-api.txt separado:** la imagen Docker instala solo lo que usa la API. Es mas chica, se construye mas rapido y tiene menos superficie de ataque. `requirements.txt` lo incluye con `-r`, asi las versiones estan en un solo lugar.
- **Modelo descargado al arrancar, no incluido en la imagen:** la imagen no depende de la version del modelo y la version cargada queda registrada en el Registry y en los logs. Como contrapartida, el servidor necesita internet y credenciales de DagsHub.
- **Deployment desde GHCR y no build en el servidor:** se despliega exactamente la imagen que paso los tests en CI.
- **Servidor en una maquina virtual:** Docker Desktop no se pudo instalar en el equipo de desarrollo (Windows sin las funciones de virtualizacion que necesita), por eso se uso una VM Ubuntu Server en VirtualBox con Docker Engine. La VM cumple el rol de servidor Linux del deployment.
- **Entorno separado para el drift:** Evidently 0.6.7 necesita numpy menor a 2.1, incompatible con la version del proyecto.

## Limitaciones conocidas y proximos pasos

- **Servidor:** el deployment corre en una maquina virtual local con una sola replica del servicio. En un entorno real se usaria un servidor o VM en la nube, con HTTPS y mas de una replica.
- **Dependencia de DagsHub:** la API descarga el modelo al arrancar; si DagsHub no responde, el servicio queda en 503 hasta reiniciarse. Una mejora seria guardar una copia local del modelo como respaldo.
- **Sin etiquetas en produccion:** el drift se mide sobre las variables de entrada y las predicciones, pero no hay datos reales de abandono para medir recall y precision en produccion.
- **Monitoreo manual:** los logs y el healthcheck se revisan con `docker compose`. No se agrego Prometheus, Grafana ni alertas automaticas, que la consigna no exige; serian el paso siguiente para un servicio con trafico real.
- **Validacion del modelo:** la comparacion de modelos usa una unica particion de test; habria que confirmarla con validacion cruzada.
- **Logs:** no registran los datos de entrada del cliente. Si se quisiera reentrenar con datos de produccion, habria que guardarlos aparte, cuidando la privacidad.

## Solucion de problemas

### dvc pull decia "Everything is up to date" sin descargar el dataset (resuelto)

Causa: el `.gitignore` tenia la regla `data/raw/*` junto con la excepcion `!data/raw/*.dvc`. Git interpreta bien ese par de reglas, pero DVC usa otra libreria (dulwich) para leer el `.gitignore` y considera ignorada la carpeta `data/raw/`. Por eso DVC no entraba a la carpeta, no encontraba `customer_churn_historical.csv.dvc`, y `dvc pull`, `dvc push`, `dvc fetch` y `dvc checkout` terminaban sin hacer nada. El problema no dependia de Windows ni de la instalacion. El push indicando el archivo `.dvc` si funcionaba porque no necesita buscarlo en las carpetas.

Solucion: el `.gitignore` ahora ignora solo los CSV con `data/raw/*.csv`. No volver a usar `data/raw/*` en este repositorio.

Para comprobar que DVC detecta el dataset:

```
dvc status
```

No debe aparecer el mensaje "There are no data or pipelines tracked in this project yet".

### dvc pull informa "Some of the cache files do not exist neither locally nor on remote"

DVC muestra este mensaje tanto si faltan las credenciales de DagsHub como si el archivo no esta en el remote. Primero configurar las credenciales y repetir `dvc pull`. Si el mensaje continua, subir el dataset con `dvc push` desde una maquina que lo tenga en `data/raw/`.

### Error de instalacion por rutas largas en Windows

Clonar el proyecto en una ruta corta (por ejemplo `C:\Proyectos\customer-churn-ml`), evitando carpetas de OneDrive, espacios o nombres largos en el path completo.

### Error 401 al conectar con MLflow

Revisar usuario y token en `.env`. El token de DagsHub tiene 40 caracteres; un espacio de mas al copiarlo provoca el error.

### dvc status -c muestra "new" para un archivo que ya esta en DagsHub

Ocurre cuando el token guardado en `.dvc/config.local` ya no es valido (por ejemplo, despues de regenerarlo en DagsHub). DVC no puede consultar el remote y muestra el archivo como si faltara subirlo. Actualizar el token:

```
dvc remote modify origin --local password <token>
```

Despues, `dvc status -c` debe mostrar "Cache and remote 'origin' are in sync".
