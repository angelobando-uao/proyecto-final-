"""Configuración y validación del host de escucha de las interfaces.

Por defecto las aplicaciones escuchan solo en localhost. Si se configura una
IP fija o ``0.0.0.0`` se registra una advertencia: exponer la app fuera de
localhost exige credenciales fuertes y, preferiblemente, HTTPS mediante un
proxy inverso.
"""

from __future__ import annotations

import ipaddress
import logging
import os
from typing import Optional

logger = logging.getLogger(__name__)

DEFAULT_HOST = "127.0.0.1"


def validate_host(value: Optional[str], *, default: str = DEFAULT_HOST) -> str:
    """Valida y normaliza una IP de escucha o el alias ``localhost``."""
    host = (value or "").strip()
    if not host:
        host = default
    if host.lower() == "localhost":
        host = DEFAULT_HOST
    try:
        ip = ipaddress.ip_address(host)
    except ValueError as exc:
        raise ValueError(
            f"El host '{host}' no es una IP válida ni 'localhost'."
        ) from exc

    normalized = str(ip)
    if ip.is_unspecified:
        logger.warning(
            "La aplicación escuchará en todas las interfaces (%s). "
            "Asegura credenciales fuertes y HTTPS mediante un proxy inverso.",
            normalized,
        )
    elif not ip.is_loopback:
        logger.warning(
            "La aplicación escuchará en %s, fuera de localhost. "
            "Asegura credenciales fuertes y HTTPS mediante un proxy inverso.",
            normalized,
        )
    return normalized


def get_bind_host(env_var: str, default: str = DEFAULT_HOST) -> str:
    """Lee el host desde una variable de entorno y lo valida."""
    return validate_host(os.environ.get(env_var), default=default)


def is_loopback(host: str) -> bool:
    """Indica si el host validado es de loopback."""
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False
