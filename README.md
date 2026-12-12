# Estimación de la composición celular a partir del metiloma obtenido mediante LP-WGS

Datos y código de análisis del proyecto de Investigación Dirigida *Estimating Cell-Type Composition from Methylomes Obtained by Low-Pass Whole-Genome Nanopore Sequencing* (Vinka Azócar Drápela y Carlos Farkas; Doctorado en Inteligencia Artificial, UCSC, 2026). El trabajo forma parte del proyecto OncoTracer (LICB, UCSC).

- Pipeline OncoTracer: https://github.com/cfarkas/oncotracer

```
Referencias GEO (247 perfiles, 9 series) → 9.496 regiones marcadoras → mezclas sintéticas
→ cobertura de 12 bibliotecas clínicas Nanopore → ED / BRM / EB50 / bVAE / SM-NNLS
→ predicciones por mezcla                                  
→ matrices de confusión, IC de Wilson, McNemar, bootstrap,
  t pareada / Wilcoxon, Bonferroni, figuras
```

## Contenido

| Ruta | Descripción |
|---|---|
| `OncoTracer_predicciones_EB50_bVAE_GSE184269.csv` | Datos principales: 9.792 filas = 576 mezclas sintéticas × 17 tipos celulares sanguíneos, construidas con los seis donantes reservados de GEO GSE184269. Contiene las fracciones conocidas y estimadas y las llamadas de presencia (umbral de 5 %) de EB50 y bVAE. |
| `OncoTracer_benchmark.ipynb` | Código que lee los datos principales, reconstruye las matrices de confusión y la tabla de resultados de la presentación y calcula los intervalos de Wilson, las pruebas de McNemar, el bootstrap por mezcla y la t pareada. |
| `data/method_comparison.csv` | Macro F1 y error medio de fracción de seis métodos (ED, BRM, SM-NNLS, bVAE, 4-MID, EB50) en los tres conjuntos de evaluación. |
| `data/cohort_depth_summary.csv` | Profundidad autosómica por plataforma en la cohorte OncoTracer (64 bibliotecas, 27 de ellas Nanopore). |
| `data/clinical_contrasts_EB50.csv` | Contrastes por donante de las fracciones de EB50 en las muestras clínicas (t de Student), con p sin ajustar y ajustados por Bonferroni (*m* = 17). |
| `analisis/mcnemar.py` | Pruebas de McNemar exactas, bootstrap por mezcla (B = 10.000, semilla 2026) para precisión, sensibilidad, especificidad y error, t pareada y Wilcoxon sobre el error por mezcla, y corrección de Bonferroni para las cinco preguntas pareadas del informe (*m* = 5, umbral 0,01). |
| `analisis/bootstrap_macroF1.py` | Bootstrap por mezcla de la diferencia de macro F1. |
| `analisis/metricas.py` | Matrices de confusión, precisión, sensibilidad y especificidad con IC 95 % de Wilson, F1 agrupado, macro F1 y error medio de fracción, calculados desde los datos principales y verificados contra el informe; Bonferroni de los contrastes clínicos (*m* = 17); figuras en español de la presentación (`figs/fig1`–`fig3`). |
| `analisis/figures_en.py` | Figuras 1 y 2 del informe, en inglés (`figs/fig_depth`, `figs/fig_confusion`). |
| `analisis/resultados_*.csv`, `analisis/resumen_*.txt` | Salidas de los scripts. |
| `figs/` | Figuras en PDF y PNG.
| `models/` | Código de los modelos (ED, BRM, EB50, bVAE y SM-NNLS) y pesos entrenados para volver a generar las predicciones de GSE184269 (ver `models/README.md`). |

## De dónde sale cada resultado del informe

| Resultado del informe | Archivo que lo produce |
|---|---|
| Fig. 1, profundidad de secuenciación | `analisis/figures_en.py` ← `data/cohort_depth_summary.csv` |
| Tabla II, cinco métodos en tres conjuntos | `data/method_comparison.csv` |
| Tabla III, métricas e IC de Wilson | `analisis/metricas.py` → `resumen_estadistico.txt` |
| Tabla III, diferencias por bootstrap | `analisis/mcnemar.py` y `analisis/bootstrap_macroF1.py` |
| Fig. 2, matrices de confusión | `analisis/figures_en.py` ← datos principales |
| Tabla IV, pruebas pareadas | `analisis/mcnemar.py` → `resumen_mcnemar.txt`; fila de macro F1: `bootstrap_macroF1.py` |
| Aplicación clínica | `data/clinical_contrasts_EB50.csv`; Bonferroni en `analisis/metricas.py` |

## Fuentes de los datos

Todos los valores de este repositorio fueron generados por el proyecto OncoTracer. Se dividen en tres grupos.

**Calculados en este repositorio.** Todas las estadísticas de la evaluación en donantes reservados, es decir, matrices de confusión, intervalos de Wilson, pruebas de McNemar, intervalos bootstrap, t pareada, Wilcoxon y corrección de Bonferroni, se calculan con los scripts de `analisis/` a partir de `OncoTracer_predicciones_EB50_bVAE_GSE184269.csv`.

**Obtenidos de OncoTracer.** Estos valores provienen del análisis de OncoTracer. El código de los modelos y los insumos para volver a generar las predicciones de GSE184269 están en `models/` (ver `models/README.md`).
- `OncoTracer_predicciones_EB50_bVAE_GSE184269.csv`: predicciones por mezcla exportadas desde OncoTracer.
- `data/method_comparison.csv`: obtenido de la comparación de métodos en sangre de OncoTracer. La columna `description` se agregó aquí.
- `data/clinical_contrasts_EB50.csv`: diferencias, IC 95 % y p sin ajustar de los contrastes por donante del análisis clínico de OncoTracer. Los p ajustados por Bonferroni (*m* = 17) se calcularon aquí.

**Resumidos de los metadatos de la cohorte.** `data/cohort_depth_summary.csv` resume por plataforma la profundidad autosómica de las 64 bibliotecas de OncoTracer registradas en sus descriptores de datos. Los datos por biblioteca no se incluyen porque corresponden a muestras de pacientes.

## Cómo reproducir

```bash
pip install -r requirements.txt
cd analisis
python mcnemar.py            # McNemar, bootstrap, t pareada, Wilcoxon, Bonferroni -> resumen_mcnemar.txt
python bootstrap_macroF1.py  # bootstrap del macro F1                             -> resumen_bootstrap_macroF1.txt
python metricas.py           # métricas, IC de Wilson, verificación, Bonferroni clínico -> resumen_estadistico.txt
python figures_en.py         # figuras del informe                                -> ../figs/
```

Para volver a generar las predicciones de EB50 y bVAE con los modelos entrenados, ver `models/README.md`. Requiere Python 3.12 y PyTorch 2.6.0, y en CPU recorre las 576 mezclas en unos 4 minutos.

## Diccionario de datos (datos principales)

| Columna | Significado |
|---|---|
| `mezcla_id` | Identificador de la mezcla (M001–M576) |
| `fila_npz_base_0` | Índice de fila en el arreglo original de OncoTracer |
| `patron_cobertura` | Uno de los 12 mapas de cobertura de bibliotecas clínicas Nanopore (C01–C12) aplicado a la mezcla |
| `codigo_tipo`, `tipo_celular`, `clase_original` | Código del tipo celular, nombre en español y etiqueta original |
| `fraccion_conocida` | Fracción real del tipo celular en la mezcla |
| `fraccion_EB50`, `fraccion_bVAE` | Fracciones estimadas |
| `presencia_conocida` | 1 si la fracción real supera el 5 % |
| `llamada_EB50`, `llamada_bVAE` | 1 si la fracción estimada supera el 5 % |
| `acierto_EB50`, `acierto_bVAE` | 1 si la llamada coincide con la realidad |
| `conjunto_exacto_EB50`, `conjunto_exacto_bVAE` | 1 si el conjunto completo de tipos presentes en la mezcla es correcto |
| `perfil_GEO_si_aportado`, `grupo_donante_GEO_si_aportado` | Perfil de origen y grupo de donante, cuando se informan |

El error medio de fracción por mezcla es la distancia de variación total, ½ Σₖ |f̂ₖ − fₖ|, en puntos porcentuales.

## Acceso a los datos y ética

Los perfiles de referencia son series públicas de GEO (GSE184269, GSE167998, GSE87196, GSE186458, GSE63409, GSE104405, GSE311289, GSE49667, GSE206842; conjunto de selección GSE35069). Los archivos de lecturas de pacientes (BAM/POD5) contienen secuencia genómica y **no** se incluyen. Su acceso está controlado dentro del protocolo OncoTracerAI, aprobado por el Comité Ético Científico del Servicio de Salud Concepción. Las muestras están seudonimizadas, es decir, se identifican con códigos (por ejemplo, ONCO-001). Las mezclas de este repositorio no contienen datos de pacientes.

## Financiamiento

FIC Capital Humano Avanzado en Inteligencia Artificial para el Biobío, UCSC, proyecto "Plataforma inteligente integrada para control y seguimiento longitudinal de cáncer infantil en la MacroRed CentroSur (OncoTracerAI)".
