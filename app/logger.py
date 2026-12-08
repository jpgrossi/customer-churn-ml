import json
import logging
from datetime import datetime, timezone

# Configuracion del log: una linea JSON por evento
logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger("churn-api")


def registrar_evento(nivel, evento, datos):
    registro = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "level": nivel,
        "event": evento
    }
    registro.update(datos)
    linea = json.dumps(registro)

    if nivel == "ERROR":
        logger.error(linea)
    elif nivel == "WARNING":
        logger.warning(linea)
    else:
        logger.info(linea)
