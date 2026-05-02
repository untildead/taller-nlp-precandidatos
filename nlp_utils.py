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
