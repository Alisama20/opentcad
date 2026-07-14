# -*- coding: utf-8 -*-
"""Genera figuras I-V y extrae parametros del MOSFET (variante alisalemstd)."""
import os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze import (DATOS, FIG, idvg, idvd, vt_maxgm, vt_constcurrent,
                     subthreshold_swing)

W, L = 1.0, 0.18      # um  (W=1um, L=180nm)
VDD = 1.2
plt.rcParams.update({"figure.dpi":130, "font.size":11, "axes.grid":True,
                     "grid.alpha":0.3, "axes.axisbelow":True})

def P(name): return os.path.join(DATOS, name)
def F(name): return os.path.join(FIG, name)

def savetxt(name, header, *cols):
    arr = np.column_stack(cols)
    np.savetxt(P(name), arr, header=header, fmt="%.6e")

# ===== 1) ID-VG lineal y saturacion =====
vg_l, id_l, _ = idvg(P("n1_idvglin_des.plt"))   # VD=0.05
vg_s, id_s, _ = idvg(P("n1_idvgsat_des.plt"))   # VD=1.0
savetxt("idvg_VD50mV.txt", "VG(V)  ID(A/um)  [VD=0.05V]", vg_l, id_l)
savetxt("idvg_VD1V.txt",   "VG(V)  ID(A/um)  [VD=1.0V]",  vg_s, id_s)

# Extraccion de parametros (lineal para VT/SS; saturacion para ION/IOFF)
vt_lin, vg_mg, gm_mg = vt_maxgm(vg_l, id_l)
vt_cc  = vt_constcurrent(vg_l, id_l, W, L)
ss_lin = subthreshold_swing(vg_l, id_l)
ss_sat = subthreshold_swing(vg_s, id_s)
def at(vg, idd, v): return float(np.interp(v, vg, idd))
ioff_lin = at(vg_l, id_l, 0.0); ion_lin = at(vg_l, id_l, VDD)
ioff_sat = at(vg_s, id_s, 0.0); ion_sat = at(vg_s, id_s, VDD)
ratio_sat = ion_sat/ioff_sat
# DIBL (mV/V): desplazamiento de VG a corriente subumbral fija (Iref) entre VD=1.0 y 0.05
def vg_at_current(vg, idd, iref):
    return float(np.interp(iref, idd, vg))   # idd creciente con vg
Iref = 1e-7   # A/um (100 nA/um), region subumbral
vg_lin_ref = vg_at_current(vg_l, id_l, Iref)
vg_sat_ref = vg_at_current(vg_s, id_s, Iref)
dibl = (vg_lin_ref - vg_sat_ref)/(1.0-0.05)*1000   # mV/V

# ID-VG lineal (escala lineal + log) VD=50mV
fig, ax1 = plt.subplots(figsize=(7,4.6))
ax1.plot(vg_l, id_l*1e6, "b-", lw=2, label="ID (lineal)")
ax1.set_xlabel("VG (V)"); ax1.set_ylabel("ID (µA/µm)", color="b")
ax1.tick_params(axis="y", labelcolor="b")
# tangente max gm
xt = np.array([vt_lin, vg_mg+0.05])
ax1.plot(xt, (gm_mg*(xt-vt_lin))*1e6, "r--", lw=1.3, label=f"tangente max gm → VT={vt_lin:.3f} V")
ax1.axvline(vt_lin, color="r", ls=":", lw=1)
ax2 = ax1.twinx()
ax2.semilogy(vg_l, id_l, "g-", lw=1.5, alpha=0.7)
ax2.set_ylabel("ID (A/µm), log", color="g"); ax2.tick_params(axis="y", labelcolor="g")
ax1.set_title("ID–VG  (VD = 50 mV)  — extracción de VT y SS")
ax1.legend(loc="upper left", fontsize=9)
fig.tight_layout(); fig.savefig(F("fig03_idvg_VD50mV.png")); plt.close(fig)

# ID-VG saturacion VD=1V (log) con ION/IOFF
fig, ax = plt.subplots(figsize=(7,4.6))
ax.semilogy(vg_s, id_s, "m-", lw=2, label="VD = 1.0 V")
ax.semilogy(vg_l, id_l, "b-", lw=1.5, alpha=0.7, label="VD = 50 mV")
ax.axhline(ioff_sat, color="r", ls="--", lw=1)
ax.plot(0.0, ioff_sat, "rv", ms=9, label=f"IOFF={ioff_sat*1e6:.3g} µA/µm")
ax.plot(VDD, ion_sat, "k^", ms=9, label=f"ION={ion_sat*1e6:.3g} µA/µm")
ax.set_xlabel("VG (V)"); ax.set_ylabel("ID (A/µm)")
ax.set_title(f"ID–VG (log) — ION/IOFF = {ratio_sat:.3g}  (VD=1V)")
ax.legend(fontsize=9); fig.tight_layout()
fig.savefig(F("fig04_idvg_log_ION_IOFF.png")); plt.close(fig)

# ===== 2) ID-VD familia =====
fig, ax = plt.subplots(figsize=(7,4.6))
cols = {"03":"#1f77b4","06":"#2ca02c","09":"#ff7f0e","12":"#d62728"}
for tag in ["03","06","09","12"]:
    vd, idd, vgv = idvd(P(f"n1_idvd_vg{tag}_des.plt"))
    vg_val = float(np.median(vgv))
    ax.plot(vd, idd*1e6, color=cols[tag], lw=2, label=f"VG = {vg_val:.1f} V")
    savetxt(f"idvd_VG{tag}.txt", f"VD(V)  ID(A/um)  [VG={vg_val:.2f}V]", vd, idd)
ax.set_xlabel("VD (V)"); ax.set_ylabel("ID (µA/µm)")
ax.set_title("Características de salida ID–VD")
ax.legend(fontsize=9); fig.tight_layout()
fig.savefig(F("fig05_idvd_familia.png")); plt.close(fig)

# ===== Resumen de parametros =====
res = f"""============================================================
 PARAMETROS EXTRAIDOS - Dispositivo base (variante alisalemstd)
 WF=4.08 eV, NA=1e17, Xj=70nm, tox=3.5nm, L=180nm, W=1um
============================================================
 VT (extrapolacion lineal, max gm, VD=50mV) = {vt_lin:.4f} V
 VT (corriente constante ID=0.1uA*W/L)      = {vt_cc:.4f} V
 Pendiente subumbral SS (VD=50mV)           = {ss_lin:.2f} mV/dec
 Pendiente subumbral SS (VD=1V)             = {ss_sat:.2f} mV/dec
 ION  (VG=VDD=1.2V, VD=1.0V)                = {ion_sat*1e6:.4f} uA/um
 IOFF (VG=0,        VD=1.0V)                = {ioff_sat*1e9:.4f} nA/um
 ION/IOFF                                   = {ratio_sat:.4g}
 ION  (VD=50mV)                             = {ion_lin*1e6:.4f} uA/um
 IOFF (VD=50mV)                             = {ioff_lin*1e9:.4f} nA/um
 DIBL (desplazamiento VT con VD)            = {dibl:.1f} mV/V
============================================================
"""
print(res)
open(P("parametros_base.txt"), "w").write(res)
