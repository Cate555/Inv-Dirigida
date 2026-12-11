"""Comparacion pareada EB50 vs bVAE con las predicciones por mezcla (GSE184269).

Entrada: ../OncoTracer_predicciones_EB50_bVAE_GSE184269.csv (576 mezclas x 17 tipos = 9.792 filas).
1. Verifica que las matrices de confusion y las metricas coinciden con las reportadas.
2. McNemar (exacta y chi2 con correccion de continuidad) sobre:
   - todas las decisiones (acierto/error),
   - solo tipos presentes (compara sensibilidad),
   - solo tipos ausentes (compara especificidad),
   - lista completa de tipos presentes por mezcla (576 pares; acierto = las 17 decisiones correctas).
   La precision no es una proporcion pareada (su denominador depende de cada metodo),
   asi que se compara con bootstrap.
3. Bootstrap por mezcla (las 17 decisiones de una mezcla no son independientes):
   IC 95 % de la diferencia EB50 - bVAE en precision, sensibilidad, especificidad y error.
4. Error de fraccion por mezcla: t pareada y Wilcoxon de rangos con signo.
5. Bonferroni con m = 5 para las cinco preguntas pareadas del informe (Tabla IV): tipos presentes,
   tipos ausentes y lista completa (McNemar), error por mezcla (t pareada) y macro F1 (bootstrap,
   en bootstrap_macroF1.py). Umbral 0,05 / 5 = 0,01. McNemar sobre todas las decisiones es complementaria
   y no entra en la familia.
"""
import csv
import math
import random
from collections import defaultdict
from pathlib import Path

from scipy import stats

AQUI = Path(__file__).resolve().parent
DATOS = AQUI.parent / "OncoTracer_predicciones_EB50_bVAE_GSE184269.csv"
REPORTADO = {"EB50": dict(VP=1228, FP=326, FN=184, VN=8054, error=18.02, macro_f1=89.9),
             "bVAE": dict(VP=1166, FP=182, FN=246, VN=8198, error=15.33, macro_f1=88.6)}
B = 10000
SEMILLA = 2026
M_FAMILIA = 5  # preguntas pareadas del informe (Tabla IV)
COMPLEMENTARIA = "todas las decisiones (acierto)"

filas = list(csv.DictReader(open(DATOS, encoding="utf-8-sig")))
assert len(filas) == 9792
por_mezcla = defaultdict(list)
for f in filas:
    por_mezcla[f["mezcla_id"]].append(f)
assert len(por_mezcla) == 576 and all(len(v) == 17 for v in por_mezcla.values())
M = ("EB50", "bVAE")


def conf(rows, m):
    c = dict(VP=0, FP=0, FN=0, VN=0)
    for f in rows:
        y, p = int(f["presencia_conocida"]), int(f[f"llamada_{m}"])
        c["VP" if y and p else "FN" if y else "FP" if p else "VN"] += 1
    return c


def metr(c):
    prec = c["VP"] / (c["VP"] + c["FP"]) if c["VP"] + c["FP"] else float("nan")
    sens = c["VP"] / (c["VP"] + c["FN"])
    esp = c["VN"] / (c["VN"] + c["FP"])
    return prec, sens, esp


def error_mezcla(rows, m):
    return 100 * 0.5 * sum(abs(float(f[f"fraccion_{m}"]) - float(f["fraccion_conocida"])) for f in rows)


def macro_f1(rows, m):
    por_tipo = defaultdict(list)
    for f in rows:
        por_tipo[f["clase_original"]].append(f)
    f1s = []
    for t, rr in por_tipo.items():
        c = conf(rr, m)
        if c["VP"] + c["FN"] == 0:
            continue  # solo tipos con positivos conocidos
        p = c["VP"] / (c["VP"] + c["FP"]) if c["VP"] + c["FP"] else 0.0
        s = c["VP"] / (c["VP"] + c["FN"])
        f1s.append(2 * p * s / (p + s) if p + s else 0.0)
    return 100 * sum(f1s) / len(f1s), len(f1s)


def mcnemar(rows, etiqueta, col="acierto"):
    b = sum(1 for f in rows if f[f"{col}_EB50"] == "1" and f[f"{col}_bVAE"] == "0")
    c = sum(1 for f in rows if f[f"{col}_EB50"] == "0" and f[f"{col}_bVAE"] == "1")
    p_exacta = stats.binomtest(b, b + c, 0.5).pvalue if b + c else 1.0
    chi2 = (abs(b - c) - 1) ** 2 / (b + c) if b + c else 0.0
    p_chi2 = stats.chi2.sf(chi2, 1)
    return dict(comparacion=etiqueta, n=len(rows), b_EB50_acierta_bVAE_falla=b,
                c_bVAE_acierta_EB50_falla=c, chi2_cc=round(chi2, 2), p_chi2=p_chi2, p_exacta=p_exacta)


out = []
# 1. Verificacion
for m in M:
    c = conf(filas, m)
    for k in ("VP", "FP", "FN", "VN"):
        assert c[k] == REPORTADO[m][k], (m, k, c[k])
    err = sum(error_mezcla(v, m) for v in por_mezcla.values()) / 576
    mf1, ntipos = macro_f1(filas, m)
    out.append(f"{m}: VP={c['VP']} FP={c['FP']} FN={c['FN']} VN={c['VN']} | error medio={err:.2f} pp "
               f"(reportado {REPORTADO[m]['error']}) | macro F1={mf1:.1f} sobre {ntipos} tipos "
               f"(reportado {REPORTADO[m]['macro_f1']})")
out.append("Verificacion: las matrices coinciden exactamente con las reportadas.\n")

# 2. McNemar
pos = [f for f in filas if f["presencia_conocida"] == "1"]
neg = [f for f in filas if f["presencia_conocida"] == "0"]
res = [mcnemar(filas, "todas las decisiones (acierto)"),
       mcnemar(pos, "tipos presentes (sensibilidad)"),
       mcnemar(neg, "tipos ausentes (especificidad)")]
# Lista completa por mezcla: una fila por mezcla; se verifica que conjunto_exacto = las 17 decisiones correctas
una = []
for v in por_mezcla.values():
    for m in M:
        assert len({f[f"conjunto_exacto_{m}"] for f in v}) == 1
        assert (v[0][f"conjunto_exacto_{m}"] == "1") == all(f[f"acierto_{m}"] == "1" for f in v)
    una.append(v[0])
res.append(mcnemar(una, "lista completa por mezcla", col="conjunto_exacto"))
out.append("Lista completa correcta: EB50 %d de 576, bVAE %d de 576" % tuple(
    sum(f[f"conjunto_exacto_{m}"] == "1" for f in una) for m in M))
out.append("McNemar EB50 vs bVAE (b = EB50 acierta y bVAE falla; c = al reves):")
for r in res:
    r["en_familia_informe"] = r["comparacion"] != COMPLEMENTARIA
    r["p_bonferroni_m5"] = min(1.0, M_FAMILIA * r["p_exacta"]) if r["en_familia_informe"] else ""
    bonf = f"p_Bonf(m=5)={r['p_bonferroni_m5']:.2e}" if r["en_familia_informe"] else "complementaria"
    out.append(f"  {r['comparacion']:34s} n={r['n']:5d} b={r['b_EB50_acierta_bVAE_falla']:4d} "
               f"c={r['c_bVAE_acierta_EB50_falla']:4d} chi2cc={r['chi2_cc']:7.2f} "
               f"p_chi2={r['p_chi2']:.2e} p_exacta={r['p_exacta']:.2e} {bonf}")
with open(AQUI / "resultados_mcnemar.csv", "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=list(res[0].keys()))
    w.writeheader()
    w.writerows(res)

# 3. Bootstrap por mezcla
ids = sorted(por_mezcla)
cache = {i: {m: (conf(por_mezcla[i], m), error_mezcla(por_mezcla[i], m)) for m in M} for i in ids}


def stats_muestra(sel):
    tot = {m: dict(VP=0, FP=0, FN=0, VN=0) for m in M}
    err = {m: 0.0 for m in M}
    for i in sel:
        for m in M:
            c, e = cache[i][m]
            for k in c:
                tot[m][k] += c[k]
            err[m] += e
    d = {}
    for j, nom in enumerate(("precision", "sensibilidad", "especificidad")):
        d[nom] = 100 * (metr(tot["EB50"])[j] - metr(tot["bVAE"])[j])
    d["error_pp"] = (err["EB50"] - err["bVAE"]) / len(sel)
    return d


obs = stats_muestra(ids)
rng = random.Random(SEMILLA)
boot = defaultdict(list)
for _ in range(B):
    s = stats_muestra([rng.choice(ids) for _ in ids])
    for k, v in s.items():
        boot[k].append(v)
out.append(f"\nBootstrap por mezcla (B={B}, semilla {SEMILLA}): diferencia EB50 - bVAE, IC 95 % percentil")
bres = []
for k in ("precision", "sensibilidad", "especificidad", "error_pp"):
    v = sorted(boot[k])
    lo, hi = v[int(0.025 * B)], v[int(0.975 * B) - 1]
    bres.append(dict(metrica=k, diferencia=round(obs[k], 2), ic95_inf=round(lo, 2), ic95_sup=round(hi, 2),
                     excluye_0=not (lo <= 0 <= hi)))
    out.append(f"  {k:14s} dif={obs[k]:+6.2f}  IC95 [{lo:+6.2f}; {hi:+6.2f}]  {'excluye 0' if not (lo <= 0 <= hi) else 'incluye 0'}")
with open(AQUI / "resultados_bootstrap_mezcla.csv", "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=list(bres[0].keys()))
    w.writeheader()
    w.writerows(bres)

# 4. Error por mezcla: pruebas pareadas
e1 = [cache[i]["EB50"][1] for i in ids]
e2 = [cache[i]["bVAE"][1] for i in ids]
d = [a - b for a, b in zip(e1, e2)]
t = stats.ttest_rel(e1, e2)
wil = stats.wilcoxon(e1, e2)
md = sum(d) / len(d)
sd = math.sqrt(sum((x - md) ** 2 for x in d) / (len(d) - 1))
mejor_bvae = sum(1 for x in d if x > 0)
out.append(f"\nError por mezcla (n=576 pares): media EB50={sum(e1)/576:.2f} pp, bVAE={sum(e2)/576:.2f} pp; "
           f"diferencia media={md:+.2f} pp (DE {sd:.2f})")
out.append(f"  t pareada: t={t.statistic:.2f}, gl=575, p={t.pvalue:.2e}, "
           f"p_Bonf(m=5)={min(1.0, M_FAMILIA * t.pvalue):.2e}")
out.append(f"  Wilcoxon de rangos con signo: W={wil.statistic:.0f}, p={wil.pvalue:.2e}")
out.append(f"  bVAE tuvo menor error en {mejor_bvae} de 576 mezclas ({100*mejor_bvae/576:.1f} %)")

txt = "\n".join(out)
(AQUI / "resumen_mcnemar.txt").write_text(txt + "\n", encoding="utf-8")
print(txt)
