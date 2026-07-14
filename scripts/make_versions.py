# -*- coding: utf-8 -*-
"""Comparacion de versiones (barrido de funcion de trabajo WG) para maximizar ION/IOFF."""
import os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze import DATOS, FIG, idvg, vt_maxgm, subthreshold_swing

plt.rcParams.update({"figure.dpi":130, "font.size":11, "axes.grid":True, "grid.alpha":0.3})
def P(n): return os.path.join(DATOS, n)
def F(n): return os.path.join(FIG, n)
def at(vg, idd, v): return float(np.interp(v, vg, idd))

VDD = 1.2
# (etiqueta, WF, prefijo de fichero)
VERS = [("v1 (base)", 4.08, "n1"),
        ("v2",        4.30, "nWF43"),
        ("v3",        4.50, "nWF45"),
        ("v4",        4.70, "nWF47")]

rows = []
fig, ax = plt.subplots(figsize=(7.2,4.8))
colors = plt.cm.viridis(np.linspace(0,0.85,len(VERS)))
for (lab, wf, pre), c in zip(VERS, colors):
    vgl, idl, _ = idvg(P(f"{pre}_idvglin_des.plt"))
    vgs, ids, _ = idvg(P(f"{pre}_idvgsat_des.plt"))
    vt, _, _ = vt_maxgm(vgl, idl)
    ss = subthreshold_swing(vgs, ids)
    ion = at(vgs, ids, VDD); ioff = at(vgs, ids, 0.0)
    ratio = ion/ioff
    rows.append((lab, wf, vt, ss, ion, ioff, ratio))
    ax.semilogy(vgs, ids, color=c, lw=2, label=f"{lab}: WF={wf:.2f} eV (VT≈{vt:.2f}V)")
ax.axvline(0, color="gray", lw=0.7)
ax.set_xlabel("V$_G$ (V)"); ax.set_ylabel("I$_D$ (A/µm)")
ax.set_title("I$_D$–V$_G$ (V$_D$=1 V) para distintas funciones de trabajo de puerta")
ax.legend(fontsize=8.5); fig.tight_layout()
fig.savefig(F("fig13_versiones_idvg.png")); plt.close(fig)

# Figura ION/IOFF y VT vs WF
wfs   = [r[1] for r in rows]; vts = [r[2] for r in rows]
ions  = [r[4] for r in rows]; ioffs = [r[5] for r in rows]; ratios = [r[6] for r in rows]
fig, ax1 = plt.subplots(figsize=(7,4.6))
ax1.semilogy(wfs, ratios, "ko-", lw=2, ms=8, label="I$_{ON}$/I$_{OFF}$")
ax1.set_xlabel("Función de trabajo de puerta WF (eV)")
ax1.set_ylabel("I$_{ON}$/I$_{OFF}$", color="k")
ax1.grid(True, which="both", alpha=0.3)
ax2 = ax1.twinx()
ax2.plot(wfs, vts, "b^--", lw=1.5, ms=7, label="V$_T$")
ax2.set_ylabel("V$_T$ (V)", color="b"); ax2.tick_params(axis="y", labelcolor="b")
best = int(np.argmax(ratios))
ax1.plot(wfs[best], ratios[best], "r*", ms=20,
         label=f"óptimo: WF={wfs[best]:.2f} eV")
ax1.legend(loc="upper left", fontsize=9)
ax1.set_title("Optimización del objetivo: I$_{ON}$/I$_{OFF}$ frente a WF")
fig.tight_layout(); fig.savefig(F("fig14_optimizacion_ION_IOFF.png")); plt.close(fig)

# Tabla
hdr = f"{'Version':12s} {'WF(eV)':7s} {'VT(V)':8s} {'SS(mV/dec)':11s} {'ION(uA/um)':11s} {'IOFF(nA/um)':12s} {'ION/IOFF':10s}"
lines = [hdr, "-"*len(hdr)]
for lab,wf,vt,ss,ion,ioff,ratio in rows:
    lines.append(f"{lab:12s} {wf:<7.2f} {vt:<8.3f} {ss:<11.1f} {ion*1e6:<11.2f} {ioff*1e9:<12.2f} {ratio:<10.4g}")
lines.append("")
lines.append(f"OPTIMO (ratio bruto simulado): {rows[best][0]} con WF={wfs[best]:.2f} eV  ->  ION/IOFF = {ratios[best]:.3g}")
lines.append("  (ION/IOFF crece monotonamente con WF: IOFF cae ~exponencialmente con VT)")
lines.append("")
lines.append("MATIZ / RECOMENDACION PRACTICA:")
lines.append("  - A WF altos ION se degrada mucho (459 -> 186 uA/um, -60% en v4) y la IOFF")
lines.append("    baja por debajo de ~pA/um, donde en un dispositivo REAL dominarian fugas")
lines.append("    no incluidas en deriva-difusion (tunel de puerta por tox=3.5nm, fuga de")
lines.append("    union/GIDL). El ratio real saturaria, no creceria sin limite.")
lines.append("  - Punto de equilibrio recomendado: WF~4.5 eV (v3, VT~0.47 V ~= VDD/2.5):")
lines.append(f"    ION/IOFF ~ {rows[2][6]:.2g} (mejora x{rows[2][6]/rows[0][6]:.0f} sobre la base) con ION~277 uA/um.")
txt = "\n".join(lines)
print(txt)
open(P("tabla_versiones.txt"), "w").write(txt + "\n")
np.savetxt(P("versiones_resumen.csv"),
           np.array([(r[1],r[2],r[3],r[4],r[5],r[6]) for r in rows]),
           header="WF(eV),VT(V),SS(mV/dec),ION(A/um),IOFF(A/um),ratio", delimiter=",", fmt="%.6e")
