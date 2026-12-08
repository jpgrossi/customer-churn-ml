# Imagen base con Python 3.12
FROM python:3.12-slim

# Carpeta de trabajo dentro del contenedor
WORKDIR /app

# Instalacion de dependencias de la API
COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

# Codigo de la API y configuracion
COPY src/ src/
COPY app/ app/

# Usuario sin permisos de administrador
RUN useradd --create-home appuser
USER appuser

# Version de la aplicacion (se pasa en el build, por ejemplo v1.0.0)
ARG APP_VERSION=dev
ENV APP_VERSION=$APP_VERSION

# Puerto de la API
EXPOSE 8000

# Arranque del servicio (el modelo se descarga de DagsHub al iniciar)
# Sin access log de uvicorn porque la API ya registra cada request
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]
