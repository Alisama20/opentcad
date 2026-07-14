# -*- coding: utf-8 -*-
"""
Analisis y figuras del MOSFET canal-N (variante alisalemstd).
Lee los ficheros .plt (DF-ISE) de SDevice, extrae parametros y genera figuras.
Uso: python analyze.py
"""
import os, re
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATOS = os.path.join(BASE, "datos")
FIG   = os.path.join(BASE, "figuras")
os.makedirs(FIG, exist_ok=True)

# --- columnas (0-based) del bloque Data, 33 datasets ---
# 0 time | Source 1-8 | Gate 9-16 | Bulk 17-24 | Drain 25-32
C = dict(time=0, Vs=1, Vg=9, Vb=17, Vd=25,
         Is=7, Ig=15, Ib=23, Id=31)

def load_plt(path, ncols=33):
    txt = open(path).read()
    m = re.search(r"Data\s*\{(.*)\}", txt, re.S)
    body = m.group(1)
    nums = np.array([float(x) for x in
                     re.findall(r"[-+]?\d+\.?\d*[eE][-+]?\d+|[-+]?\d+\.?\d+", body)])
    n = (len(nums)//ncols)*ncols
    return nums[:n].reshape(-1, ncols)

def idvg(path):
    d = load_plt(path)
    return d[:, C["Vg"]], np.abs(d[:, C["Id"]]), d[:, C["Vd"]]

def idvd(path):
    d = load_plt(path)
    return d[:, C["Vd"]], np.abs(d[:, C["Id"]]), d[:, C["Vg"]]

# ---- Extraccion de parametros ----
def vt_maxgm(vg, idd):
    """VT por extrapolacion lineal en el punto de maxima transconductancia."""
    gm = np.gradient(idd, vg)
    k = int(np.argmax(gm))
    vt = vg[k] - idd[k]/gm[k]
    return vt, vg[k], gm[k]

def vt_constcurrent(vg, idd, W=1.0, L=0.18, icrit_per_sq=0.1e-6):
    """VT por corriente constante: ID = icrit*(W/L)."""
    ic = icrit_per_sq*(W/L)
    if np.max(idd) < ic:
        return np.nan
    return float(np.interp(ic, idd, vg))

def subthreshold_swing(vg, idd):
    """SS minimo (mV/dec) en la region subumbral (ID creciente, log)."""
    good = idd > 0
    vg, idd = vg[good], idd[good]
    logI = np.log10(idd)
    dlog = np.gradient(logI, vg)        # dec/V
    # region subumbral: pendiente positiva y por debajo de ~1uA/um
    mask = (idd < 1e-6) & (dlog > 0)
    if mask.sum() < 2:
        mask = dlog > 0
    ss = 1e3/np.max(dlog[mask])         # mV/dec
    return ss

def fmt(x):
    return f"{x:.4e}" if abs(x) < 1e-2 or abs(x) > 1e3 else f"{x:.4f}"
