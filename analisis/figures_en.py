"""Figuras del informe de Investigacion Dirigida (etiquetas en ingles, como el informe).

Lee ../data/cohort_depth_summary.csv y ../OncoTracer_predicciones_EB50_bVAE_GSE184269.csv
y escribe ../figs/fig_depth.{pdf,png} y ../figs/fig_confusion.{pdf,png}.
"""
from pathlib import Path
import csv

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
FIGS = ROOT / "figs"
FIGS.mkdir(exist_ok=True)

BLUE = "#257de0"
TXT, TXT2, GRID = "#191919", "#666666", "#e5e5e5"
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 8, "axes.edgecolor": TXT2, "axes.labelcolor": TXT, "xtick.color": TXT2,
    "ytick.color": TXT2, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
})


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(FIGS / f"{name}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


# Fig. 1: profundidad de secuenciacion por plataforma (mediana y RIC)
rows = list(csv.DictReader(open(ROOT / "data" / "cohort_depth_summary.csv", encoding="utf-8")))
fig, ax = plt.subplots(figsize=(3.5, 1.25))
for i, r in enumerate(rows):
    med, p25, p75 = float(r["median_depth_x"]), float(r["p25_x"]), float(r["p75_x"])
    ax.plot([p25, p75], [i, i], color=BLUE, lw=2.5, solid_capstyle="round")
    ax.plot(med, i, "o", color=BLUE, mec="white", ms=6)
    ax.text(p75 + 0.06, i, f"{med:.2f}×", va="center", fontsize=7, color=TXT)
ax.set_yticks(range(len(rows)), [f'{r["group"]} (n={r["n_libraries"]})' for r in rows])
ax.invert_yaxis()
ax.set_xlabel("Autosomal depth (×): median and IQR")
ax.set_xlim(0, 2.6)
ax.grid(axis="x", color=GRID, lw=0.6)
ax.set_axisbelow(True)
fig.tight_layout()
save(fig, "fig_depth")

# Fig. 2: matrices de confusion recalculadas desde las predicciones por mezcla
pred = list(csv.DictReader(open(ROOT / "OncoTracer_predicciones_EB50_bVAE_GSE184269.csv", encoding="utf-8-sig")))
conf = {}
for m in ("EB50", "bVAE"):
    y = np.array([int(r["presencia_conocida"]) for r in pred])
    p = np.array([int(r[f"llamada_{m}"]) for r in pred])
    conf[m] = np.array([[np.sum((y == 1) & (p == 1)), np.sum((y == 1) & (p == 0))],
                        [np.sum((y == 0) & (p == 1)), np.sum((y == 0) & (p == 0))]])
    print(m, "VP FN / FP VN =", conf[m].tolist())

cmap = LinearSegmentedColormap.from_list("blue", ["#f4f8fe", "#84b9f3", "#1757ac"])
fig, axes = plt.subplots(1, 2, figsize=(3.5, 1.75))
for ax, (name, mat) in zip(axes, conf.items()):
    ax.imshow(np.log10(mat), cmap=cmap, vmin=2, vmax=4)
    for i in range(2):
        for j in range(2):
            v = int(mat[i, j])
            ax.text(j, i, f"{v:,}", ha="center", va="center", color="white" if v > 1000 else TXT, fontsize=8)
    ax.set_xticks([0, 1], ["Present", "Absent"])
    ax.set_yticks([0, 1], ["Present", "Absent"])
    ax.set_title(name, fontsize=9, color=TXT)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xlabel("Predicted", fontsize=7)
axes[0].set_ylabel("Known", fontsize=7)
fig.tight_layout(w_pad=1.2)
save(fig, "fig_confusion")
print("Figuras en", FIGS)
