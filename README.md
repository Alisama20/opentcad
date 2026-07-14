# MOSFET-TCAD-Sentaurus

2D TCAD drift-diffusion simulation of a **180 nm n-channel MOSFET** on a p-type Si substrate using **Synopsys Sentaurus** (SDE + SDevice + Inspect, vX-2025.09). Generates the complete I–V characterisation (ID–VG transfer curves, ID–VD output curves), extracts key figures of merit (V_T, SS, g_m, I_ON/I_OFF, DIBL), and optimises the gate metal work function to maximise the I_ON/I_OFF ratio.

## Repository structure

```
MOSFET-TCAD-Sentaurus/
├── sentaurus/
│   ├── sde_dvs.cmd              # SDE — device geometry, doping, meshing
│   ├── sdevice_idvg_des.cmd     # SDevice — ID–VG sweep (VD = 50 mV and 1.2 V)
│   ├── sdevice_idvd_des.cmd     # SDevice — ID–VD sweep (family of curves)
│   ├── sdevice_op_des.cmd       # SDevice — operating-point snapshot
│   ├── inspect_ins.cmd          # Inspect — VT / gm / ION / IOFF / SS extraction
│   ├── mos_models.par           # Physical model parameters
│   ├── gtree.dat                # Sentaurus Workbench project tree
│   └── REPRODUCIR.sh            # Shell script to reproduce all simulations
├── scripts/
│   ├── parse_plt.py             # DF-ISE .plt file parser
│   ├── analyze.py               # Core analysis module (VT, SS, gm, ION/IOFF, DIBL)
│   ├── make_iv_figures.py       # ID–VG and ID–VD figure generator
│   ├── make_mesh_figures.py     # Mesh and device geometry figures
│   ├── make_profile_figures.py  # Doping, E-field, electron density profiles
│   └── make_versions.py         # Work-function sweep and ION/IOFF optimisation
├── data/
│   ├── idvg_VD50mV.txt          # ID–VG data at VD = 50 mV
│   ├── idvg_VD1V.txt            # ID–VG data at VD = 1.2 V
│   ├── idvd_VG03/06/09/12.txt   # ID–VD curves at four gate biases
│   ├── parametros_base.txt      # Extracted figures of merit (base design)
│   ├── versiones_resumen.csv    # ION/IOFF/VT summary across WF sweep
│   ├── cut_dop_*.csv            # Doping profile cuts (vertical / lateral)
│   ├── cut_edens_*.csv          # Electron density cuts (ON / subthreshold / VT)
│   └── cut_efield_*.csv         # Electric field cuts near drain
├── figures/
│   ├── fig01a_malla_completa.png
│   ├── fig01b_malla_canal.png
│   ├── fig01c_malla_drenador.png
│   ├── fig02a_dopado_vertical.png
│   ├── fig02b_dopado_lateral.png
│   ├── fig03_idvg_VD50mV.png
│   ├── fig04_idvg_log_ION_IOFF.png
│   ├── fig05_idvd_familia.png
│   ├── fig11_campo_drenador.png
│   ├── fig12_distribucion_electrones.png
│   ├── fig13_versiones_idvg.png
│   └── fig14_optimizacion_ION_IOFF.png
├── docs/
│   ├── EXPLICACION_DEL_TRABAJO.txt  # Lab notebook / detailed workflow guide
│   └── INFORMACION ADICIONAL.txt    # Professor Q&A on simulation parameters
├── .gitattributes
├── .gitignore
└── README.md
```

---

## Device specification

| Parameter | Value |
|---|---|
| Technology node | 180 nm |
| Channel type | n-MOSFET (NMOS) |
| Substrate | p-type Si, $N_A = 1\times10^{17}$ cm⁻³ |
| Source/Drain doping | $N_{SD} = 5\times10^{18}$ cm⁻³ (n-type) |
| Gate oxide thickness | $t_{\rm ox} = 3.5$ nm |
| Junction depth | $X_j = 70$ nm |
| Channel length | $L = 180$ nm |
| Channel width | $W = 1\,\mu$m (2D → per unit width) |
| Supply voltage | $V_{DD} = 1.2$ V |

---

## Physical models (SDevice)

| Model | Setting |
|---|---|
| Mobility | `DopingDep + HighFieldSaturation + Enormal` |
| Effective intrinsic density | `OldSlotboom` (bandgap narrowing) |
| Recombination | `SRH` with $F_\tau = 0.8$ scaling |
| Transport equation | Drift-diffusion |
| Newton solver | Fully coupled, 30 iterations, tol = $10^{-5}$ |

---

## Results

### 1. Device geometry and mesh

![Full mesh](figures/fig01a_malla_completa.png)

*Complete MOSFET mesh (SDE adaptive refinement). Regions: Si substrate (bulk), SiO₂ gate oxide, polysilicon gate, source and drain n⁺ implants.*

![Channel mesh detail](figures/fig01b_malla_canal.png)

*Mesh refinement at the Si–SiO₂ interface (channel region). Fine mesh ($\sim$1 nm) resolves the inversion layer and captures vertical electric field accurately.*

---

### 2. Doping profiles

![Doping profiles](figures/fig02a_dopado_vertical.png)

*Vertical doping profiles through the source region (top) and along the surface (bottom), showing the abrupt source/drain junctions and the p-type channel background.*

---

### 3. Transfer curve ID–VG

![ID-VG linear](figures/fig03_idvg_VD50mV.png)

*Linear transfer curve at $V_D = 50$ mV. Threshold voltage extracted by the maximum-$g_m$ method: $V_T = $ extracted value. The linear region confirms the expected MOSFET behaviour.*

![ID-VG log ION IOFF](figures/fig04_idvg_log_ION_IOFF.png)

*Log-scale ID–VG at $V_D = 50$ mV. Key figures of merit annotated: $I_{\rm ON}$, $I_{\rm OFF}$, subthreshold swing $SS = d V_G / d\log I_D$.*

---

### 4. Output curves ID–VD

![ID-VD family](figures/fig05_idvd_familia.png)

*Family of ID–VD output curves for $V_G = 0.3, 0.6, 0.9, 1.2$ V. Linear (triode) and saturation regions clearly visible; pinch-off sets in near $V_{DS} \approx V_{GS} - V_T$.*

---

### 5. Electric field and carrier distribution

![Electric field at drain](figures/fig11_campo_drenador.png)

*Lateral electric field $E_x$ near the drain junction at $V_D = V_{DD}$. The peak field determines hot-carrier injection risk and sets the DIBL.*

![Electron density](figures/fig12_distribucion_electrones.png)

*Electron density vs depth at three bias conditions: subthreshold ($V_G < V_T$), at threshold, and in strong inversion ($V_G = V_{DD}$). The inversion channel forms within $\sim$5 nm of the interface.*

---

### 6. Work-function optimisation

Four gate metal work functions were simulated ($\Phi_M = 4.08, 4.30, 4.50, 4.70$ eV) at fixed device geometry to find the $I_{\rm ON}/I_{\rm OFF}$ optimum.

![WF comparison ID-VG](figures/fig13_versiones_idvg.png)

*Overlay of log-scale ID–VG curves for the four work-function variants. Increasing $\Phi_M$ shifts $V_T$ upward, reducing $I_{\rm OFF}$ but also $I_{\rm ON}$.*

![ION IOFF optimisation](figures/fig14_optimizacion_ION_IOFF.png)

*$I_{\rm ON}/I_{\rm OFF}$ ratio and $V_T$ vs gate work function $\Phi_M$. The optimal trade-off is at $\Phi_M = 4.50$ eV ($I_{\rm ON}/I_{\rm OFF} \approx 4.7\times10^7$, $I_{\rm ON} \approx 277\,\mu$A/$\mu$m).*

---

## Reproducing the simulations

### Requirements
- Synopsys Sentaurus TCAD (SDE, SDevice, Inspect) — tested on vX-2025.09
- Sentaurus Workbench (SWB) for GUI workflow, or command-line execution

### Running with Sentaurus

```bash
cd sentaurus/
bash REPRODUCIR.sh   # runs SDE → SDevice (all sweeps) → Inspect sequentially
```

### Post-processing (Python)

```bash
pip install numpy matplotlib scipy
python scripts/make_iv_figures.py
python scripts/make_mesh_figures.py
python scripts/make_profile_figures.py
python scripts/make_versions.py
```

Figures are written to `figures/`.

---

## Author

**A. S. Amari Rabah**

Developed as part of the coursework for *Characterization, Simulation and Modeling of Electronic Nanodevices* — Master's Degree in Physics: Radiation, Nanotechnology, Particles and Astrophysics, University of Granada, Spain.
