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
