# Modelos

La carpeta `oncotracer-benchmarks/` contiene el código de los modelos y los insumos mínimos necesarios para volver a generar las predicciones de GSE184269 (donantes reservados) que se analizan en este repositorio.

## Contenido

| Archivo | Descripción |
|---|---|
| `blood.py` | Programa principal. `replay` vuelve a inferir las fracciones con los pesos entrenados y las compara con las predicciones archivadas. `fit` vuelve a entrenar un modelo, pero requiere los datos de entrenamiento del paquete completo de OncoTracer, que no se incluyen aquí. |
| `models/neural.py` | ED, encoder-decoder supervisado (PyTorch). |
| `models/core.py` | BRM, mezcla bayesiana de lecturas beta-binomial ajustada por EM, y SM-NNLS. |
| `models/variational.py` | bVAE, variational autoencoder de muestras bulk. |
| `models/ensembles.py` | Promedio ponderado de estimadores. EB50 es el promedio 0,5 ED + 0,5 BRM. |
| `models/region_transformer.py`, `models/packed.py` | Transformer regional (XAttn). No es parte de este proyecto, pero `blood.py` lo importa y `replay` lo verifica junto a los demás métodos. |
| `metadata/xattn_protocol.json` | Parámetros del transformer regional. |
| `metadata/geo.tsv`, `metadata/reference_profiles.tsv` | Series GEO de origen, con enlace, y perfiles de referencia con su estudio, grupo de donante y partición. |
| `training/final/panel.npz` | Panel de referencia: 17 tipos celulares y 9.496 regiones marcadoras. |
| `training/final/fit.json` | Semillas y parámetros del ajuste final. |
| `training/final/GSE184269_unseen_donors.npz` | Conteos regionales de las 576 mezclas de GSE184269. |
| `training/final/weights/` | Pesos entrenados de ED (`ED.npz`, 55 MB), bVAE, aVAE y XAttn. |
| `inputs/blood/GSE184269_unseen_donors.npz` | Fracciones conocidas y predicciones archivadas de cada método, con las que `replay` compara. |
| `requirements*.txt` | Versiones usadas: NumPy 1.26.4, SciPy 1.12.0, pandas 2.3.3 y PyTorch 2.6.0. |

## Ejecución

Con Python 3.12, desde `models/oncotracer-benchmarks/`:

```bash
python -m pip install -r requirements-training.txt
OPENBLAS_NUM_THREADS=1 python blood.py replay --partition final --dataset GSE184269_unseen_donors --limit 13
```

Sin `--limit` recorre las 576 mezclas. Las columnas `encoder_BRM_consensus` (EB50) y `bulk_vae` (bVAE) del archivo de `inputs/blood/` son las fracciones de `OncoTracer_predicciones_EB50_bVAE_GSE184269.csv`.

## Referencias

Los perfiles de referencia provienen de series públicas de GEO y conservan las atribuciones y condiciones de uso de sus fuentes. Las mezclas son sintéticas y no contienen lecturas, metilación medida ni identificadores de pacientes. Las arquitecturas y los parámetros de entrenamiento se describen en la sección III-C del informe del proyecto.
