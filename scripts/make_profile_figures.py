# -*- coding: utf-8 -*-
"""Figuras de perfiles: dopado (#2), distribucion de electrones (#12), campo E (#11)."""
import os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze import DATOS, FIG

plt.rcParams.update({"figure.dpi":130, "font.size":11, "axes.grid":True, "grid.alpha":0.3})
def P(n): return os.path.join(DATOS, n)
def F(n): return os.path.join(FIG, n)

def read_csv(name, cols):
    d = np.genfromtxt(P(name), delimiter=",", skip_header=1)
    return [d[:, c] for c in cols]

# ================= #2  PERFIL DE DOPADO =================
# Vertical por la fuente: Doping(neto) vs profundidad
yv, dopv = read_csv("cut_dop_vert_source.csv", [0, 1])
order = np.argsort(yv); yv, dopv = yv[order], dopv[order]
fig, ax = plt.subplots(figsize=(6.6,4.6))
ax.semilogy(yv*1e3, np.abs(dopv), "b-", lw=2)
# marcar union (cambio de signo)
sign = np.sign(dopv); idx = np.where(np.diff(sign) != 0)[0]
xj = yv[idx[0]]*1e3 if len(idx) else None
if xj: ax.axvline(xj, color="r", ls="--", lw=1.2, label=f"unión N+/P  ≈ {xj:.0f} nm")
ax.set_xlabel("profundidad y (nm)"); ax.set_ylabel("|Dopado neto| (cm$^{-3}$)")
ax.set_title("Perfil de dopado vertical por la fuente (x = 0.10 µm)")
ax.legend(); fig.tight_layout(); fig.savefig(F("fig02a_dopado_vertical.png")); plt.close(fig)
print("OK fig02a  Xj_extraido(nm)=", round(xj,1) if xj else None)

# Lateral en superficie: Doping(neto) vs x  (symlog para ver N+/P/N+)
xl, dopl = read_csv("cut_dop_lat_surface.csv", [0, 1])
order = np.argsort(xl); xl, dopl = xl[order], dopl[order]
fig, ax = plt.subplots(figsize=(7.2,4.4))
ax.plot(xl*1e3, dopl, "b-", lw=2)
ax.set_yscale("symlog", linthresh=1e16)
ax.axhline(0, color="k", lw=0.6)
for xx,lab in [(200,"S/canal"),(380,"canal/D")]:
    ax.axvline(xx, color="r", ls=":", lw=1)
ax.set_xlabel("x (nm) — dirección del canal"); ax.set_ylabel("Dopado neto (cm$^{-3}$)")
ax.set_title("Perfil de dopado lateral en superficie (y = 3 nm):  N+ / P / N+")
fig.tight_layout(); fig.savefig(F("fig02b_dopado_lateral.png")); plt.close(fig)
print("OK fig02b")

# ================= #12 DISTRIBUCION DE ELECTRONES =================
fig, ax = plt.subplots(figsize=(6.8,4.6))
labels = {"sub":"V$_G$ < V$_T$  (−0.1 V)", "vt":"V$_G$ ≈ V$_T$  (0.05 V)", "on":"V$_G$ > V$_T$  (1.0 V)"}
cols = {"sub":"#1f77b4","vt":"#ff7f0e","on":"#d62728"}
for tag in ["sub","vt","on"]:
    y, ne = read_csv(f"cut_edens_{tag}.csv", [0, 1])
    o = np.argsort(y); y, ne = y[o], ne[o]
    ne = np.clip(ne, 1, None)
    ax.semilogy(y*1e3, ne, color=cols[tag], lw=2, label=labels[tag])
ax.set_xlim(0, 60)
ax.set_xlabel("profundidad y bajo la puerta (nm)"); ax.set_ylabel("densidad de electrones (cm$^{-3}$)")
ax.set_title("Distribución de electrones bajo la puerta (x = 0.29 µm, V$_D$=50 mV)")
ax.legend(); fig.tight_layout(); fig.savefig(F("fig12_distribucion_electrones.png")); plt.close(fig)
print("OK fig12")

# ================= #11 CAMPO ELECTRICO CERCA DEL DRENADOR =================
xl, Ex, Ey = read_csv("cut_efield_lat.csv", [0, 1, 3])
o = np.argsort(xl); xl, Ex, Ey = xl[o], Ex[o], Ey[o]
Emag = np.sqrt(Ex**2 + Ey**2)
imax = int(np.argmax(Emag)); xmax = xl[imax]*1e3; Emax = Emag[imax]
fig, ax = plt.subplots(figsize=(7.2,4.6))
ax.plot(xl*1e3, np.abs(Ex)*1e-6, label="|E$_x$| (lateral)", lw=1.6)
ax.plot(xl*1e3, np.abs(Ey)*1e-6, label="|E$_y$| (vertical)", lw=1.2, alpha=0.8)
ax.plot(xl*1e3, Emag*1e-6, "k-", label="|E| total", lw=2)
ax.axvline(380, color="r", ls=":", lw=1, label="unión canal/drenador")
ax.plot(xmax, Emax*1e-6, "r*", ms=14, label=f"máx = {Emax*1e-6:.2f} MV/cm @ x={xmax:.0f}nm")
ax.set_xlabel("x (nm)"); ax.set_ylabel("Campo eléctrico (MV/cm)")
ax.set_title("Campo eléctrico en superficie (V$_G$=V$_D$=1.2 V) — máximo cerca del drenador")
ax.legend(fontsize=8.5); fig.tight_layout(); fig.savefig(F("fig11_campo_drenador.png")); plt.close(fig)
np.savetxt(P("efield_lateral_superficie.txt"),
           np.column_stack([xl, Ex, Ey, Emag]),
           header="x(um)  Ex(V/cm)  Ey(V/cm)  |E|(V/cm)  [VG=VD=1.2V, y=2nm]", fmt="%.6e")
print(f"OK fig11  Emax={Emax*1e-6:.3f} MV/cm  @ x={xmax:.1f} nm")
