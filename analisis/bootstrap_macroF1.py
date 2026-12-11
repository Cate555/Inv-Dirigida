"""Bootstrap por mezcla de la diferencia de macro F1 entre EB50 y bVAE (GSE184269, 6 donantes no vistos).
Complementa mcnemar.py, que no compara el macro F1.
Entrada: ../OncoTracer_predicciones_EB50_bVAE_GSE184269.csv (576 mezclas x 17 tipos = 9.792 filas).
Macro F1 = promedio del F1 de los tipos con al menos un positivo conocido (en cada remuestreo se usan
los tipos con positivos en esa muestra). Se remuestrean mezclas completas, porque las 17 decisiones
de una mezcla no son independientes.
Salida: resultados_bootstrap_macroF1.csv y resumen_bootstrap_macroF1.txt
"""
import csv
from pathlib import Path

import numpy as np

AQUI = Path(__file__).resolve().parent
DATOS = AQUI.parent / "OncoTracer_predicciones_EB50_bVAE_GSE184269.csv"
REPORTADO = {"EB50": 89.9, "bVAE": 88.6}
B = 10000
SEMILLA = 2026
M = ("EB50", "bVAE")

filas = list(csv.DictReader(open(DATOS, encoding="utf-8-sig")))
assert len(filas) == 9792
ids = sorted({f["mezcla_id"] for f in filas})
tipos = sorted({f["codigo_tipo"] for f in filas})
assert len(ids) == 576 and len(tipos) == 17
im = {m: i for i, m in enumerate(ids)}
it = {t: i for i, t in enumerate(tipos)}

# C[metodo][mezcla, tipo, (VP, FP, FN)]
C = {m: np.zeros((576, 17, 3)) for m in M}
for f in filas:
    i, j = im[f["mezcla_id"]], it[f["codigo_tipo"]]
    real = int(f["presencia_conocida"])
    for m in M:
        pred = int(f[f"llamada_{m}"])
        if real and pred:
            C[m][i, j, 0] += 1
        elif pred and not real:
            C[m][i, j, 1] += 1
        elif real and not pred:
            C[m][i, j, 2] += 1


def macro_f1(tot):
    """tot: (17, 3) con VP, FP, FN por tipo. Promedio del F1 de los tipos con positivos (VP + FN > 0)."""
    vp, fp, fn = tot[:, 0], tot[:, 1], tot[:, 2]
    con_pos = (vp + fn) > 0
    f1 = 2 * vp[con_pos] / (2 * vp[con_pos] + fp[con_pos] + fn[con_pos])
    return 100 * f1.mean(), int(con_pos.sum())


obs = {m: macro_f1(C[m].sum(axis=0)) for m in M}
for m in M:
    assert abs(obs[m][0] - REPORTADO[m]) < 0.06, (m, obs[m])
dif_obs = obs["EB50"][0] - obs["bVAE"][0]

rng = np.random.default_rng(SEMILLA)
pesos = rng.multinomial(576, np.full(576, 1 / 576), size=B)  # veces que entra cada mezcla en cada remuestreo
dif = np.empty(B)
for b in range(B):
    w = pesos[b][:, None, None]
    dif[b] = macro_f1((C["EB50"] * w).sum(axis=0))[0] - macro_f1((C["bVAE"] * w).sum(axis=0))[0]
lo, hi = np.percentile(dif, [2.5, 97.5])
p_boot = min(1.0, 2 * min((dif <= 0).mean(), (dif >= 0).mean()))

lineas = [
    f"Macro F1 en GSE184269 (576 mezclas, {obs['EB50'][1]} tipos con positivos)",
    f"  EB50 = {obs['EB50'][0]:.2f} %   bVAE = {obs['bVAE'][0]:.2f} %   (coinciden con lo reportado: 89,9 y 88,6)",
    f"Bootstrap por mezcla (B = {B}, semilla {SEMILLA}): diferencia EB50 - bVAE",
    f"  dif = {dif_obs:+.2f} pp   IC 95 % percentil [{lo:+.2f}; {hi:+.2f}]   {'excluye 0' if (lo > 0 or hi < 0) else 'incluye 0'}",
    f"  p bootstrap bilateral aprox. = {p_boot:.3f}",
    "Nota: p nominal; las 576 mezclas comparten 6 donantes.",
]
(AQUI / "resumen_bootstrap_macroF1.txt").write_text("\n".join(lineas) + "\n", encoding="utf-8")
with open(AQUI / "resultados_bootstrap_macroF1.csv", "w", newline="", encoding="utf-8") as fh:
    w = csv.writer(fh)
    w.writerow(["metrica", "EB50", "bVAE", "diferencia", "ic95_inf", "ic95_sup", "excluye_0", "p_bootstrap"])
    w.writerow(["macro_f1", round(obs["EB50"][0], 2), round(obs["bVAE"][0], 2), round(dif_obs, 2),
                round(lo, 2), round(hi, 2), bool(lo > 0 or hi < 0), round(p_boot, 4)])
print("\n".join(lineas))
