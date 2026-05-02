"""
nlp_utils.py
============
Utilidades reutilizables para el taller de NLP/BERT sobre publicaciones políticas
en redes sociales (precandidatos presidenciales Colombia 2026).

Autor: Taller NLP - Maestría / Diplomado.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from unidecode import unidecode


# ---------------------------------------------------------------------------
# 1. Lectura robusta de CSV
# ---------------------------------------------------------------------------

def leer_csv_robusto(ruta: str, **kwargs) -> pd.DataFrame:
    """Lee un CSV probando codificaciones: utf-8-sig, utf-8, latin1, cp1252."""
    ultimo_error: Optional[Exception] = None
    for enc in ("utf-8-sig", "utf-8", "latin1", "cp1252"):
        try:
            return pd.read_csv(ruta, encoding=enc, **kwargs)
        except (UnicodeDecodeError, UnicodeError) as exc:
            ultimo_error = exc
        except Exception as exc:
            ultimo_error = exc
            break
    raise RuntimeError(
        f"No se pudo leer el archivo {ruta} con ninguna codificación: {ultimo_error}"
    )


# ---------------------------------------------------------------------------
# 2. Limpieza y normalización
# ---------------------------------------------------------------------------

_RE_URL = re.compile(r"https?://\S+|www\.\S+")
_RE_ESPACIOS = re.compile(r"\s+")
_RE_BASURA = re.compile(r"[^\w\sáéíóúüñ#@.,!?¡¿:;\-\"\'/()]+", re.IGNORECASE)


def quitar_tildes(texto: str) -> str:
    """Elimina diacríticos preservando ñ."""
    if not isinstance(texto, str):
        return ""
    nfd = unicodedata.normalize("NFD", texto)
    sin_tildes = "".join(
        ch for ch in nfd
        if not unicodedata.combining(ch) or ch == "\u0303"
    )
    return unicodedata.normalize("NFC", sin_tildes)


def limpiar_texto(texto: str) -> str:
    """
    Limpieza estándar: minúsculas, sin URLs, sin basura, conserva tildes/#/@.
    """
    if not isinstance(texto, str):
        return ""
    t = texto.lower()
    t = _RE_URL.sub(" ", t)
    t = _RE_BASURA.sub(" ", t)
    t = _RE_ESPACIOS.sub(" ", t).strip()
    return t


def texto_para_matching(texto: str) -> str:
    """Versión normalizada sin tildes para matching de alias y keywords."""
    if not isinstance(texto, str):
        return ""
    t = limpiar_texto(texto)
    t = unidecode(t)
    t = re.sub(r"[^a-z0-9#@\s]", " ", t)
    t = _RE_ESPACIOS.sub(" ", t).strip()
    return t
