# -*- coding: utf-8 -*-
"""Dibuja el mallado del MOSFET a partir del fichero DF-ISE .grd (tdx -dd)."""
import os, re, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.patches import Rectangle
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze import DATOS, FIG

GRD = os.path.join(DATOS, "n1_msh_ex.grd")

def parse_grd(path):
    txt = open(path).read()
    def section(name, n):
        m = re.search(name + r"\s*\((\d+)\)\s*\{", txt)
        start = m.end()
        nums = re.findall(r"[-+]?\d+\.?\d*(?:[eE][-+]?\d+)?", txt[start:start+ n*40 + 200000])
        return nums
    # Vertices
    mv = re.search(r"Vertices\s*\((\d+)\)\s*\{", txt); nv = int(mv.group(1))
    after = txt[mv.end():]
    vnums = re.findall(r"[-+]?\d+\.\d+e[-+]?\d+", after)[:nv*2]
    V = np.array(list(map(float, vnums))).reshape(-1, 2)
    # Edges
    me = re.search(r"Edges\s*\((\d+)\)\s*\{", txt); ne = int(me.group(1))
    aftere = txt[me.end():]
    # edges son enteros (indices), tomar 2*ne enteros antes del cierre '}'
    eblock = aftere[:aftere.index("}")]
    enums = re.findall(r"-?\d+", eblock)[:ne*2]
    E = np.array(list(map(int, enums))).reshape(-1, 2)
    return V, E

# Geometria (um)
LSD, Lg, Xj, tox = 0.20, 0.18, 0.07, 0.0035
xS2, xD1, xD2 = LSD, LSD+Lg, 2*LSD+Lg

def draw(V, E, xlim, ylim, fname, title, annotate=True, figsize=(8, 5.2)):
    segs = V[E]                      # (ne,2,2)
    fig, ax = plt.subplots(figsize=figsize)
    lc = LineCollection(segs, colors="#3060a0", linewidths=0.35, alpha=0.8)
    ax.add_collection(lc)
    # oxido sombreado
    ax.add_patch(Rectangle((xS2, -tox), Lg, tox, facecolor="#ffd27f",
                 edgecolor="none", alpha=0.55, zorder=0))
    # uniones metalurgicas S/D (lineas)
    for xj in (xS2, xD1):
        ax.plot([xj, xj], [0, Xj], color="#d62728", lw=1.0, ls="--", alpha=0.7, zorder=3)
    if annotate:
        ax.text((xS2+xD1)/2, -tox-0.004, "Puerta (G) / óxido", ha="center",
                va="bottom", fontsize=9, color="#8a5a00")
        ax.text(LSD/2, -0.004, "Fuente N+", ha="center", fontsize=9, color="#114")
        ax.text((xD1+xD2)/2, -0.004, "Drenador N+", ha="center", fontsize=9, color="#114")
        ax.text((xS2+xD1)/2, Xj+0.01, "Canal (sustrato P)", ha="center", fontsize=9, color="#114")
    ax.set_xlim(*xlim); ax.set_ylim(*ylim)
    ax.invert_yaxis()                # profundidad hacia abajo, oxido arriba
    ax.set_xlabel("x  (µm)  — dirección del canal")
    ax.set_ylabel("profundidad y  (µm)")
    ax.set_title(title)
    ax.set_aspect("equal", adjustable="box")
    fig.savefig(os.path.join(FIG, fname), bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print("OK", fname)

if __name__ == "__main__":
    V, E = parse_grd(GRD)
    print(f"vertices={len(V)} edges={len(E)}  x:[{V[:,0].min():.3f},{V[:,0].max():.3f}] "
          f"y:[{V[:,1].min():.4f},{V[:,1].max():.3f}]")
    draw(V, E, (-0.01, xD2+0.01), (-tox-0.02, 0.52),
         "fig01a_malla_completa.png",
         "Mallado completo — MOSFET canal-N (L=180 nm, tox=3.5 nm)")
    draw(V, E, (xS2-0.05, xD1+0.05), (-tox-0.008, 0.09),
         "fig01b_malla_canal.png",
         "Mallado: canal e interfaz Si/SiO₂ (refinado ×Fg=1.5)",
         annotate=False, figsize=(8.5, 3.6))
    draw(V, E, (xD1-0.06, xD2*0.55+0.06), (-tox-0.006, 0.14),
         "fig01c_malla_drenador.png",
         "Mallado: unión\ndel drenador",
         annotate=False, figsize=(4.0, 6.4))
