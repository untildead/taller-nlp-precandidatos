# Taller NLP / Deep Learning — Precandidatos Presidenciales Colombia 2026

Análisis de ~7.500 publicaciones de redes sociales para estudiar el tono,
los temas y la evolución temporal de la conversación digital sobre
precandidatos presidenciales en Colombia.

## Estructura del proyecto

```
├── nlp_utils.py                          # Módulo de utilidades reutilizables
├── taller_nlp_precandidatos_bert.ipynb   # Notebook principal (ejecutado)
├── output/                               # CSV y gráficos generados
│   ├── base_procesada.csv
│   ├── menciones_precandidatos_formato_largo.csv
│   ├── resumen_tono_precandidato.csv
│   ├── resumen_temas.csv
│   ├── resumen_negatividad_temas.csv
│   ├── resumen_impacto_tono.csv
│   └── *.png                             # Gráficos de cada pregunta
├── Base clase(Post) (2).csv              # Datos de entrada (posts)
└── Base clase(Pilares) (1).csv           # Datos de entrada (pilares)
```

## Pipeline metodológico

1. Carga robusta y diagnóstico de datos
2. Limpieza y normalización del texto
3. Detección heurística de precandidatos (n-gramas, hashtags, NER)
4. Diccionario editable de alias
5. Consolidación de menciones
6. Análisis de tono con BERT (pysentimiento/robertuito-sentiment-analysis)
7. Clasificación temática híbrida (keywords + Sentence-BERT)
8. Respuestas analíticas a las 4 preguntas del taller
9. Evolución temporal
10. Exportación de resultados

## Preguntas del taller

1. ¿Qué tono predomina hacia cada precandidato?
2. ¿Qué temas generan más conversación?
3. ¿Qué temas concentran más negatividad?
4. ¿Las menciones con más interacciones tienen un tono distinto?

## Requisitos

- Python 3.10+
- Ver `requirements.txt`

## Autor

Taller NLP — Maestría / Diplomado en Deep Learning
