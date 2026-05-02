"""
nlp_utils.py
============
Utilidades reutilizables para el taller de NLP/BERT sobre publicaciones políticas
en redes sociales (precandidatos presidenciales Colombia 2026).

Diseñado para ser usado desde el notebook `taller_nlp_precandidatos_bert.ipynb`,
pero también funciona como librería independiente.

Estructura de funciones:
    - Lectura robusta de CSV (varias codificaciones).
    - Limpieza y normalización de texto.
    - Construcción de patrones para matching de alias.
    - Detección de precandidatos en un texto a partir de un diccionario de alias.
    - Clasificación temática por pilares (matching de palabras clave).
    - Cómputo de sentimiento con un modelo transformer en español, en lotes.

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
    """
    Lee un CSV probando varias codificaciones comunes.

    Probamos en orden: utf-8-sig, utf-8, latin1, cp1252.
    Esto cubre la mayoría de exportaciones (Excel español, herramientas web, etc.).

    Parameters
    ----------
    ruta : str
        Ruta absoluta o relativa al archivo.
    **kwargs : dict
        Argumentos adicionales para pandas.read_csv.

    Returns
    -------
    pd.DataFrame
    """
    ultimo_error: Optional[Exception] = None
    for enc in ("utf-8-sig", "utf-8", "latin1", "cp1252"):
        try:
            return pd.read_csv(ruta, encoding=enc, **kwargs)
        except (UnicodeDecodeError, UnicodeError) as exc:
            ultimo_error = exc
        except Exception as exc:  # pragma: no cover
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
# Caracteres que NO queremos preservar (controles raros, símbolos extraños).
# Conservamos letras (incluyendo tildes y ñ), números, espacios, # @, signos básicos.
_RE_BASURA = re.compile(r"[^\w\sáéíóúüñ#@.,!?¡¿:;\-\"'/()]+", re.IGNORECASE)


def quitar_tildes(texto: str) -> str:
    """Elimina diacríticos preservando ñ. Útil para matching."""
    if not isinstance(texto, str):
        return ""
    # unidecode convierte ñ -> n. Para conservar la ñ usamos NFD manualmente.
    nfd = unicodedata.normalize("NFD", texto)
    sin_tildes = "".join(
        ch for ch in nfd
        if not unicodedata.combining(ch) or ch == "̃"  # ~ de la ñ
    )
    # Volvemos a NFC.
    return unicodedata.normalize("NFC", sin_tildes)


def limpiar_texto(texto: str) -> str:
    """
    Limpieza estándar para análisis (texto_limpio).

    - convierte a minúsculas,
    - elimina URLs,
    - colapsa espacios,
    - conserva tildes, hashtags (#), menciones (@), signos básicos,
    - elimina caracteres extraños (emojis, símbolos no estándar).

    Parameters
    ----------
    texto : str

    Returns
    -------
    str
    """
    if not isinstance(texto, str):
        return ""
    t = texto.lower()
    t = _RE_URL.sub(" ", t)
    t = _RE_BASURA.sub(" ", t)
    t = _RE_ESPACIOS.sub(" ", t).strip()
    return t


def texto_para_matching(texto: str) -> str:
    """
    Versión normalizada para *matching* de alias y palabras clave:
    - sin tildes,
    - en minúsculas,
    - sin URLs,
    - sin caracteres extraños,
    - con espacios colapsados.
    """
    if not isinstance(texto, str):
        return ""
    t = limpiar_texto(texto)
    t = unidecode(t)        # quita TODOS los diacríticos (ñ -> n)
    t = re.sub(r"[^a-z0-9#@\s]", " ", t)
    t = _RE_ESPACIOS.sub(" ", t).strip()
    return t


# ---------------------------------------------------------------------------
# 3. Detección heurística de candidatos (n-gramas capitalizados, hashtags, @)
# ---------------------------------------------------------------------------

_PALABRA_CAP = r"[A-ZÁÉÍÓÚÑ][a-záéíóúñ]+"
_RE_NOMBRE_COMPUESTO = re.compile(
    rf"\b(?:{_PALABRA_CAP})(?:\s+(?:de|del|la|las|los|y))?(?:\s+{_PALABRA_CAP}){{1,3}}\b"
)
_RE_HASHTAG = re.compile(r"#\w+")
_RE_MENCION = re.compile(r"@[\w\.]+")


def contar_nombres_propios(textos: Iterable[str], stopwords: Optional[set] = None) -> Counter:
    """Cuenta secuencias de 2-4 palabras capitalizadas en una colección de textos."""
    stop = stopwords or set()
    cnt: Counter = Counter()
    for t in textos:
        if not isinstance(t, str):
            continue
        for m in _RE_NOMBRE_COMPUESTO.findall(t):
            clave = unidecode(m).lower().strip()
            if clave in stop or len(clave) < 6:
                continue
            cnt[clave] += 1
    return cnt


def contar_hashtags(textos: Iterable[str]) -> Counter:
    cnt: Counter = Counter()
    for t in textos:
        if isinstance(t, str):
            for h in _RE_HASHTAG.findall(t):
                cnt[h.lower()] += 1
    return cnt


def contar_menciones(textos: Iterable[str]) -> Counter:
    cnt: Counter = Counter()
    for t in textos:
        if isinstance(t, str):
            for m in _RE_MENCION.findall(t):
                cnt[m.lower()] += 1
    return cnt


# ---------------------------------------------------------------------------
# 4. Matching de alias de precandidatos
# ---------------------------------------------------------------------------

def _alias_a_patron(alias: str) -> re.Pattern:
    """
    Convierte un alias en un patrón regex robusto.

    - Normaliza el alias (quita tildes, minúsculas).
    - Si empieza con '#' o '@', se trata como token literal.
    - En otro caso, se compila con \b...\b para evitar matchear subcadenas
      (e.g. 'petro' dentro de 'petroleo').
    - Las palabras se separan con \s+ para tolerar espacios extra.
    """
    a = unidecode(alias).lower().strip()
    if not a:
        return re.compile(r"$^")  # patrón vacío que nunca matchea
    if a.startswith("#") or a.startswith("@"):
        return re.compile(re.escape(a) + r"(?!\w)")
    palabras = re.split(r"\s+", a)
    cuerpo = r"\s+".join(re.escape(p) for p in palabras)
    return re.compile(rf"(?<!\w){cuerpo}(?!\w)")


def compilar_alias(diccionario: Dict[str, Sequence[str]]) -> Dict[str, List[re.Pattern]]:
    """
    Para cada precandidato, compila todos sus alias en patrones regex.

    Parameters
    ----------
    diccionario : Dict[str, Sequence[str]]
        Mapeo nombre_canonico -> lista de alias.

    Returns
    -------
    Dict[str, List[re.Pattern]]
    """
    return {
        nombre: [_alias_a_patron(a) for a in alias if a]
        for nombre, alias in diccionario.items()
    }


def detectar_candidatos(
    texto_match: str,
    patrones: Dict[str, List[re.Pattern]],
) -> List[str]:
    """
    Devuelve la lista de precandidatos cuyos alias aparecen en el texto.

    Parameters
    ----------
    texto_match : str
        Texto YA normalizado (usar `texto_para_matching`).
    patrones : Dict[str, List[re.Pattern]]
        Salida de `compilar_alias`.

    Returns
    -------
    List[str]
        Lista única, ordenada alfabéticamente, de precandidatos detectados.
    """
    if not isinstance(texto_match, str) or not texto_match:
        return []
    detectados: List[str] = []
    for nombre, regexes in patrones.items():
        if any(rx.search(texto_match) for rx in regexes):
            detectados.append(nombre)
    return sorted(set(detectados))


def candidato_principal(
    texto_match: str,
    patrones: Dict[str, List[re.Pattern]],
    detectados: List[str],
) -> Optional[str]:
    """
    Determina el candidato 'principal' por número de coincidencias en el texto.

    Reglas:
    - Si la lista detectados es vacía, retorna None.
    - Si hay un solo candidato, retorna ese.
    - Si hay varios, elige el de mayor número de matches; en empate, alfabético.
    """
    if not detectados:
        return None
    if len(detectados) == 1:
        return detectados[0]
    conteos = []
    for nombre in detectados:
        total = sum(len(rx.findall(texto_match)) for rx in patrones[nombre])
        conteos.append((total, nombre))
    conteos.sort(key=lambda x: (-x[0], x[1]))
    return conteos[0][1]


# ---------------------------------------------------------------------------
# 5. Clasificación temática por pilares (matching de keywords)
# ---------------------------------------------------------------------------

def parsear_keywords(cadena: str) -> List[str]:
    """Convierte la cadena 'kw1, kw2, kw3, ...' del CSV de pilares en lista."""
    if not isinstance(cadena, str):
        return []
    items = [k.strip() for k in cadena.split(",")]
    return [k for k in items if k and len(k) >= 2]


def construir_patrones_pilares(
    df_pilares: pd.DataFrame,
    col_tema: str = "tema",
    col_keywords: str = "palabras_clave",
    col_excluir: str = "palabras_a_excluir",
    minlen_kw: int = 3,
) -> Dict[str, Tuple[List[re.Pattern], List[re.Pattern]]]:
    """
    A partir del DataFrame de pilares, devuelve para cada tema una tupla
    (patrones_incluir, patrones_excluir).
    """
    patrones: Dict[str, Tuple[List[re.Pattern], List[re.Pattern]]] = {}
    for _, fila in df_pilares.iterrows():
        tema = str(fila.get(col_tema, "")).strip()
        if not tema:
            continue
        kws = parsear_keywords(fila.get(col_keywords, ""))
        kws = [k for k in kws if len(k) >= minlen_kw]
        excl = parsear_keywords(fila.get(col_excluir, "")) if col_excluir in fila.index else []
        pat_inc = [_alias_a_patron(k) for k in kws]
        pat_exc = [_alias_a_patron(k) for k in excl]
        patrones[tema] = (pat_inc, pat_exc)
    return patrones


def clasificar_pilares(
    texto_match: str,
    patrones: Dict[str, Tuple[List[re.Pattern], List[re.Pattern]]],
    umbral_minimo: int = 1,
) -> Tuple[List[str], Dict[str, int]]:
    """
    Devuelve (pilares_detectados, conteo_por_pilar).

    Un pilar se asigna si número_de_keywords_encontradas >= umbral_minimo
    Y ninguna palabra-de-exclusión aparece en el texto. Si hay exclusión,
    se descuenta y si tras descuento queda < umbral_minimo, no se asigna.
    """
    pilares: List[str] = []
    conteos: Dict[str, int] = {}
    if not isinstance(texto_match, str) or not texto_match:
        return pilares, conteos
    for tema, (inc, exc) in patrones.items():
        n_inc = sum(1 for rx in inc if rx.search(texto_match))
        n_exc = sum(1 for rx in exc if rx.search(texto_match))
        score = n_inc - n_exc
        if score >= umbral_minimo:
            pilares.append(tema)
            conteos[tema] = score
    return pilares, conteos


def pilar_principal(conteos: Dict[str, int]) -> Optional[str]:
    if not conteos:
        return None
    return max(conteos.items(), key=lambda kv: (kv[1], kv[0]))[0]


# ---------------------------------------------------------------------------
# 6. Sentimiento con BERT/transformers en lotes
# ---------------------------------------------------------------------------

def _silenciar_warnings_hf():
    """Silencia warnings cosméticos de HuggingFace / transformers."""
    import os, logging
    os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    for name in ("transformers", "transformers.modeling_utils",
                 "huggingface_hub", "sentence_transformers"):
        logging.getLogger(name).setLevel(logging.ERROR)


def construir_pipeline_sentimiento(
    nombre_modelo: str = "pysentimiento/robertuito-sentiment-analysis",
    device: Optional[int] = None,
    batch_size: int = 16,
):
    """
    Construye un pipeline de sentiment-analysis con HuggingFace transformers.

    Por defecto usa `pysentimiento/robertuito-sentiment-analysis`, un modelo
    RoBERTa preentrenado en español de redes sociales (Twitter/X), con tres
    clases: POS / NEG / NEU. Es el más adecuado para texto político informal.

    Si no hay GPU, device=-1 (CPU). El batch_size permite procesar 7K+ posts
    en CPU en tiempo razonable.
    """
    _silenciar_warnings_hf()
    from transformers import AutoTokenizer, AutoModelForSequenceClassification, pipeline
    import torch

    if device is None:
        device = 0 if torch.cuda.is_available() else -1

    tokenizer = AutoTokenizer.from_pretrained(nombre_modelo)
    modelo = AutoModelForSequenceClassification.from_pretrained(nombre_modelo)
    nlp = pipeline(
        "sentiment-analysis",
        model=modelo,
        tokenizer=tokenizer,
        top_k=None,            # devuelve probabilidades de TODAS las clases
        device=device,
        truncation=True,
        max_length=256,
        batch_size=batch_size,
    )
    return nlp


_MAPA_TONO = {
    "POS": "positivo", "POSITIVE": "positivo", "POSITIVO": "positivo", "LABEL_2": "positivo",
    "NEG": "negativo", "NEGATIVE": "negativo", "NEGATIVO": "negativo", "LABEL_0": "negativo",
    "NEU": "neutral", "NEUTRAL": "neutral", "NEUTRO": "neutral", "LABEL_1": "neutral",
}


def _normalizar_label(label: str) -> str:
    return _MAPA_TONO.get(str(label).upper(), str(label).lower())


def inferir_tono_lotes(
    pipeline_obj,
    textos: Sequence[str],
    batch_size: int = 16,
    max_chars: int = 500,
) -> pd.DataFrame:
    """
    Infiera el tono de una lista de textos en lotes usando un pipeline HF.

    Trunca cada texto a max_chars caracteres antes de pasar al modelo (el
    pipeline también trunca por tokens, esto es una salvaguarda extra).

    Devuelve un DataFrame con columnas:
        tono : str  (positivo / negativo / neutral)
        score_tono : float  (probabilidad de la clase ganadora)
        prob_positivo, prob_negativo, prob_neutral : float
    """
    from tqdm.auto import tqdm

    textos_in = [
        (t if isinstance(t, str) else "")[:max_chars]
        for t in textos
    ]
    filas = []
    for inicio in tqdm(range(0, len(textos_in), batch_size), desc="Sentimiento BERT"):
        lote = textos_in[inicio: inicio + batch_size]
        # Reemplaza vacíos por espacio para que el modelo no falle.
        lote = [x if x.strip() else " " for x in lote]
        try:
            preds = pipeline_obj(lote)
        except Exception as exc:  # pragma: no cover
            preds = [[{"label": "NEU", "score": 1.0}]] * len(lote)
        for predicciones in preds:
            probas = {"positivo": 0.0, "negativo": 0.0, "neutral": 0.0}
            mejor_label, mejor_score = "neutral", 0.0
            for p in predicciones:
                lab = _normalizar_label(p["label"])
                sc = float(p["score"])
                if lab in probas:
                    probas[lab] = sc
                if sc > mejor_score:
                    mejor_label, mejor_score = lab, sc
            filas.append(
                {
                    "tono": mejor_label,
                    "score_tono": mejor_score,
                    "prob_positivo": probas["positivo"],
                    "prob_negativo": probas["negativo"],
                    "prob_neutral": probas["neutral"],
                }
            )
    return pd.DataFrame(filas)


# ---------------------------------------------------------------------------
# 7. Helpers analíticos
# ---------------------------------------------------------------------------

def explotar_candidatos(df: pd.DataFrame, col: str = "candidatos_mencionados") -> pd.DataFrame:
    """Pasa la base a formato largo: una fila por (publicación, candidato mencionado)."""
    if col not in df.columns:
        raise KeyError(f"La columna {col} no existe.")
    largo = df.copy()
    largo = largo.explode(col).rename(columns={col: "candidato"})
    largo = largo[largo["candidato"].notna() & (largo["candidato"] != "")]
    largo = largo.reset_index(drop=True)
    return largo


def cuantilizar(serie: pd.Series, n_cuantiles: int = 3, etiquetas=None) -> pd.Series:
    """Convierte una métrica numérica en grupos por cuantiles (bajo/medio/alto)."""
    etiquetas = etiquetas or ["bajo", "medio", "alto"][:n_cuantiles]
    serie_num = pd.to_numeric(serie, errors="coerce").fillna(0)
    try:
        return pd.qcut(serie_num, q=n_cuantiles, labels=etiquetas, duplicates="drop")
    except ValueError:
        # Si todos los valores son iguales, devuelve una sola clase.
        return pd.Series([etiquetas[0]] * len(serie_num), index=serie.index)
