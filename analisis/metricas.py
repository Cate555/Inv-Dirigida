"""Metricas de deteccion y cuantificacion de EB50 y bVAE en la prueba final (GSE184269).

Entrada: ../OncoTracer_predicciones_EB50_bVAE_GSE184269.csv (576 mezclas x 17 tipos = 9.792 filas),
../data/clinical_contrasts_EB50.csv y ../data/cohort_depth_summary.csv.
1. Calcula las matrices de confusion desde las predicciones por mezcla (umbral de presencia 5 %).
2. Calcula precision, sensibilidad y especificidad con IC 95 % de Wilson, F1 agrupado, macro F1
   (sobre los tipos con al menos un positivo conocido) y error medio de fraccion por mezcla,
   1/2 sum_k |f_est - f_conocida|, en puntos porcentuales. Verifica cada valor contra el informe.
3. Aplica la correccion de Bonferroni (m = 17 fracciones) a los contrastes clinicos de EB50.
   Los p sin ajustar vienen del analisis clinico de OncoTracer (t de Student, varianza combinada),
   porque las fracciones por donante no son publicas.
4. Dibuja las figuras en espanol usadas en la presentacion (fig1-fig3).
La comparacion pareada de EB50 y bVAE (McNemar, bootstrap, t pareada y Wilcoxon) esta en mcnemar.py.
"""
import csv
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import FuncFormatter

AQUI = Path(__file__).resolve().parent
RAIZ = AQUI.parent
DATOS = RAIZ / "OncoTracer_predicciones_EB50_bVAE_GSE184269.csv"
FIGS = RAIZ / "figs"
FIGS.mkdir(exist_ok=True)

M = ("EB50", "bVAE")
N_MEZCLAS, N_TIPOS = 576, 17
M_CLINICO = 17  # fracciones probadas en cada contraste clinico

# Valores del informe (Tabla III, Fig. 2 y Seccion IV-B), solo para verificar
INFORME = {
    "EB50": dict(VP=1228, FP=326, FN=184, VN=8054, precision=79.0, sensibilidad=87.0,
                 especificidad=96.1, f1_agrupado=82.8, macro_f1=89.9, error_pp=18.02),
    "bVAE": dict(VP=1166, FP=182, FN=246, VN=8198, precision=86.5, sensibilidad=82.6,
                 especificidad=97.8, f1_agrupado=84.5, macro_f1=88.6, error_pp=15.33),
}

TIPOS_ES = {
    "Monocytes": "Monocitos", "Naive B cells": "Linfocitos B virgenes",
    "Memory B cells": "Linfocitos B de memoria", "Lymphoid progenitors": "Progenitores linfoides",
    "Memory CD4 T cells": "T CD4 de memoria", "Memory CD8 T cells": "T CD8 de memoria",
}


# ---------------------------------------------------------------------------
# Funciones
# ---------------------------------------------------------------------------
def wilson(k, n, z=1.959964):
    """IC 95 % de Wilson para una proporcion k/n."""
    p = k / n
    den = 1 + z**2 / n
    centro = (p + z**2 / (2 * n)) / den
    medio = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / den
    return p, centro - medio, centro + medio


def confusion(rows, m):
    c = dict(VP=0, FP=0, FN=0, VN=0)
    for f in rows:
        y, p = f["presencia_conocida"] == "1", f[f"llamada_{m}"] == "1"
        c["VP" if y and p else "FN" if y else "FP" if p else "VN"] += 1
    return c


def proporciones(c):
    return {
        "precision": (c["VP"], c["VP"] + c["FP"]),
        "sensibilidad": (c["VP"], c["VP"] + c["FN"]),
        "especificidad": (c["VN"], c["VN"] + c["FP"]),
    }


def f1(c):
    p = c["VP"] / (c["VP"] + c["FP"]) if c["VP"] + c["FP"] else 0.0
    s = c["VP"] / (c["VP"] + c["FN"])
    return 2 * p * s / (p + s) if p + s else 0.0


def macro_f1(rows, m):
    por_tipo = defaultdict(list)
    for f in rows:
        por_tipo[f["clase_original"]].append(f)
    f1s = [f1(confusion(rr, m)) for rr in por_tipo.values()
           if any(f["presencia_conocida"] == "1" for f in rr)]
    return 100 * sum(f1s) / len(f1s), len(f1s)


def error_medio(por_mezcla, m):
    err = [100 * 0.5 * sum(abs(float(f[f"fraccion_{m}"]) - float(f["fraccion_conocida"])) for f in rr)
           for rr in por_mezcla.values()]
    return sum(err) / len(err)


# ---------------------------------------------------------------------------
# 1-2. Metricas desde las predicciones por mezcla y verificacion contra el informe
# ---------------------------------------------------------------------------
filas = list(csv.DictReader(open(DATOS, encoding="utf-8-sig")))
por_mezcla = defaultdict(list)
for f in filas:
    por_mezcla[f["mezcla_id"]].append(f)
assert len(filas) == N_MEZCLAS * N_TIPOS
assert len(por_mezcla) == N_MEZCLAS and all(len(v) == N_TIPOS for v in por_mezcla.values())

CONF = {m: confusion(filas, m) for m in M}
salida, lineas = [], [f"Decisiones por metodo: {N_MEZCLAS} mezclas x {N_TIPOS} tipos = {len(filas)}"]
for m in M:
    c, ref = CONF[m], INFORME[m]
    for k in ("VP", "FP", "FN", "VN"):
        assert c[k] == ref[k], f"{m} {k}: {c[k]} vs informe {ref[k]}"
    lineas.append(f"{m}: VP={c['VP']} FP={c['FP']} FN={c['FN']} VN={c['VN']}")
    for met, (k, n) in proporciones(c).items():
        p, lo, hi = wilson(k, n)
        assert abs(round(100 * p, 1) - ref[met]) <= 0.05, f"{m} {met}: {100*p:.2f} vs informe {ref[met]}"
        salida.append({"metodo": m, "metrica": met, "k": k, "n": n, "estimacion_pct": round(100 * p, 2),
                       "ic95_inf_pct": round(100 * lo, 2), "ic95_sup_pct": round(100 * hi, 2),
                       "informe_pct": ref[met]})
        lineas.append(f"  {met:14s} {100*p:5.1f} %  IC95 Wilson [{100*lo:.1f}; {100*hi:.1f}]  ({k}/{n})")
    otras = {"f1_agrupado": 100 * f1(c), "macro_f1": macro_f1(filas, m)[0],
             "error_pp": error_medio(por_mezcla, m)}
    for met, v in otras.items():
        dec = 2 if met == "error_pp" else 1
        assert abs(round(v, dec) - ref[met]) <= 0.5 * 10**-dec, f"{m} {met}: {v:.3f} vs informe {ref[met]}"
        salida.append({"metodo": m, "metrica": met, "k": "", "n": "", "estimacion_pct": round(v, 2),
                       "ic95_inf_pct": "", "ic95_sup_pct": "", "informe_pct": ref[met]})
    lineas.append(f"  F1 agrupado {otras['f1_agrupado']:.1f} %, macro F1 {otras['macro_f1']:.1f} % "
                  f"(sobre {macro_f1(filas, m)[1]} tipos con positivos), error medio {otras['error_pp']:.2f} pp")
lineas.append("Verificacion: todas las metricas coinciden con el informe.")

with open(AQUI / "resultados_metricas.csv", "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=list(salida[0].keys()))
    w.writeheader()
    w.writerows(salida)

# ---------------------------------------------------------------------------
# 3. Aplicacion clinica: Bonferroni con m = 17
# ---------------------------------------------------------------------------
umbral = 0.05 / M_CLINICO
lineas.append(f"\nAplicacion clinica (EB50): Bonferroni con m={M_CLINICO} (umbral p < {umbral:.4f})")
apl = []
for r in csv.DictReader(open(RAIZ / "data" / "clinical_contrasts_EB50.csv", encoding="utf-8")):
    p = float(r["p_raw"])
    p_adj = min(1.0, p * M_CLINICO)
    assert abs(p_adj - float(r["p_bonferroni_m17"])) < 1e-4, r
    tipo = TIPOS_ES.get(r["cell_type"], r["cell_type"])
    apl.append({"contraste": r["contrast"], "tipo": tipo, "dif_pp": float(r["difference_pp"]),
                "ic95": f"[{r['ci95_low']}; {r['ci95_high']}]", "p_crudo": p,
                "p_bonferroni": round(p_adj, 4), "sobrevive": p_adj < 0.05})
    lineas.append(f"  {r['contrast']:46s} {tipo:24s} d={float(r['difference_pp']):+6.2f} "
                  f"p={p:.5f} p_bonf={p_adj:.4f} {'SOBREVIVE' if p_adj < 0.05 else '-'}")
with open(AQUI / "resultados_aplicacion.csv", "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=list(apl[0].keys()))
    w.writeheader()
    w.writerows(apl)

(AQUI / "resumen_estadistico.txt").write_text("\n".join(lineas) + "\n", encoding="utf-8")
print("\n".join(lineas))

# ---------------------------------------------------------------------------
# 4. Figuras en espanol (paleta: azul = EB50, naranja = bVAE)
# ---------------------------------------------------------------------------
AZUL, NARANJA = "#257de0", "#f47230"
TXT, TXT2, GRID = "#191919", "#666666", "#e5e5e5"
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 8, "axes.edgecolor": TXT2, "axes.labelcolor": TXT, "xtick.color": TXT2,
    "ytick.color": TXT2, "axes.spines.top": False, "axes.spines.right": False,
    "pdf.fonttype": 42,
})
COMA = FuncFormatter(lambda x, _: f"{x:g}".replace(".", ","))


def guardar(fig, nombre):
    for ext in ("pdf", "png"):
        fig.savefig(FIGS / f"{nombre}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


# Fig. 1 - matrices de confusion (filas: realidad, columnas: prediccion)
cmap = LinearSegmentedColormap.from_list("azul", ["#f4f8fe", "#84b9f3", "#1757ac"])
fig, axes = plt.subplots(1, 2, figsize=(3.5, 1.75))
for ax, m in zip(axes, M):
    c = CONF[m]
    mat = np.array([[c["VP"], c["FN"]], [c["FP"], c["VN"]]])
    ax.imshow(np.log10(mat), cmap=cmap, vmin=2, vmax=4)
    for i in range(2):
        for j in range(2):
            v = mat[i, j]
            ax.text(j, i, f"{v:,}".replace(",", "."), ha="center", va="center",
                    color="white" if v > 1000 else TXT, fontsize=8)
    ax.set_xticks([0, 1], ["Presente", "Ausente"])
    ax.set_yticks([0, 1], ["Presente", "Ausente"])
    ax.set_title(m, fontsize=9, color=TXT)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xlabel("Predicción", fontsize=7)
axes[0].set_ylabel("Realidad", fontsize=7)
fig.tight_layout(w_pad=1.2)
guardar(fig, "fig1_matrices_confusion")

# Fig. 2 - metricas con IC 95 % de Wilson
fig, ax = plt.subplots(figsize=(3.5, 1.6))
mets = ["precision", "sensibilidad", "especificidad"]
for off, (m, color, mk) in zip((-0.12, 0.12), (("EB50", AZUL, "o"), ("bVAE", NARANJA, "s"))):
    for i, met in enumerate(mets):
        p, lo, hi = wilson(*proporciones(CONF[m])[met])
        ax.errorbar(100 * p, i + off, xerr=[[100 * (p - lo)], [100 * (hi - p)]], fmt=mk,
                    color=color, ms=4.5, capsize=2, lw=1.2,
                    label=m if i == 0 else None, mec="white", mew=0.6)
ax.set_yticks(range(3), ["Precisión", "Sensibilidad", "Especificidad"])
ax.invert_yaxis()
ax.set_xlabel("% (IC 95 % de Wilson)")
ax.set_xlim(75, 100)
ax.grid(axis="x", color=GRID, lw=0.6)
ax.set_axisbelow(True)
ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=7)
fig.tight_layout()
guardar(fig, "fig2_metricas_ic")

# Fig. 3 - profundidad autosomica por grupo (mediana y P25-P75)
NOMBRES = {"Illumina FFPE": "Illumina parafina", "Illumina fresh": "Illumina fresca",
           "Nanopore fresh": "Nanopore fresca"}
grupos = [(f"{NOMBRES[r['group']]} (n={r['n_libraries']})", float(r["median_depth_x"]),
           float(r["p25_x"]), float(r["p75_x"]))
          for r in csv.DictReader(open(RAIZ / "data" / "cohort_depth_summary.csv", encoding="utf-8"))]
fig, ax = plt.subplots(figsize=(3.5, 1.3))
for i, (g, med, p25, p75) in enumerate(grupos):
    ax.plot([p25, p75], [i, i], color=AZUL, lw=2.5, solid_capstyle="round")
    ax.plot(med, i, "o", color=AZUL, mec="white", ms=6)
    ax.text(p75 + 0.06, i, f"{med:.2f}×".replace(".", ","), va="center", fontsize=7, color=TXT)
ax.set_yticks(range(len(grupos)), [g[0] for g in grupos])
ax.invert_yaxis()
ax.set_xlabel("Profundidad autosómica (×): mediana y P25–P75")
ax.set_xlim(0, 2.6)
ax.xaxis.set_major_formatter(COMA)
ax.grid(axis="x", color=GRID, lw=0.6)
ax.set_axisbelow(True)
fig.tight_layout()
guardar(fig, "fig3_profundidad_eda")
print(f"\nFiguras en {FIGS}")
