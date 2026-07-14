#!/bin/bash
# =====================================================================
# REPRODUCIR.sh - Reproduce TODA la simulacion del MOSFET (variante alisalemstd)
# Requiere Sentaurus en el PATH (sde, sdevice, tdx).  Ejecutar en este directorio.
#   Objetivo de diseno: Maximizar ION/IOFF
#   Parametros: Fa=2.0 (Na=1e17) Fd=1.0 (Nsd=5e18) Fg=1.5 (malla) Ftau=0.8 (vida media)
#               tox=3.5nm  L=180nm  WF_base=4.08 eV
# =====================================================================
set -e

# --- Parametros geometricos (um) y de dopado (cm^-3) ---
Lg=0.18 ; tox=0.0035 ; Xj=0.07 ; Na=1e17 ; Nsd=5e18
PAR=mos_models.par

sub_sde() { sed -e "s/@Lg@/$Lg/g" -e "s/@tox@/$tox/g" -e "s/@Xj@/$Xj/g" \
                -e "s/@Na@/$Na/g" -e "s/@Nsd@/$Nsd/g" -e "s/@node@/1/g" sde_dvs.cmd; }

sub_dev() { # $1=plantilla  usa vars: WK VD VG VGMAX VGSTART VDMAX OUT
  sed -e "s/@WK@/$WK/g" -e "s/@grid@/n1_msh.tdr/g" -e "s/@tdrdat@/${OUT}_des.tdr/g" \
      -e "s/@plot@/${OUT}_des.plt/g" -e "s/@log@/${OUT}_des.log/g" -e "s/@parameter@/$PAR/g" \
      -e "s/@Vd@/$VD/g" -e "s/@Vg@/$VG/g" -e "s/@Vgmax@/$VGMAX/g" \
      -e "s/@Vgstart@/$VGSTART/g" -e "s/@Vdmax@/$VDMAX/g" "$1" > ${OUT}.cmd; }

echo "### 1. Malla (SDE + snmesh) ###"
sub_sde > n1_sde_dvs.cmd
sde -e -l n1_sde_dvs.cmd

echo "### 2. ID-VG dispositivo base (WF=4.08): lineal (VD=50mV) y saturacion (VD=1V) ###"
VGSTART=-0.5 ; VGMAX=1.2 ; WK=4.08
VD=0.05 ; OUT=n1_idvglin ; sub_dev sdevice_idvg_des.cmd ; sdevice ${OUT}.cmd
VD=1.0  ; OUT=n1_idvgsat ; sub_dev sdevice_idvg_des.cmd ; sdevice ${OUT}.cmd

echo "### 3. ID-VD familia (VG=0.3,0.6,0.9,1.2) ###"
VDMAX=1.2
for vg in 0.3 0.6 0.9 1.2; do
  VG=$vg ; OUT=n1_idvd_vg$(echo $vg|tr -d '.') ; sub_dev sdevice_idvd_des.cmd ; sdevice ${OUT}.cmd
done

echo "### 4. Puntos de operacion (distribucion de e- y campo E) ###"
VD=0.05 ; VG=-0.1 ; OUT=n1_op_sub ; sub_dev sdevice_op_des.cmd ; sdevice ${OUT}.cmd
VD=0.05 ; VG=0.05 ; OUT=n1_op_vt  ; sub_dev sdevice_op_des.cmd ; sdevice ${OUT}.cmd
VD=0.05 ; VG=1.0  ; OUT=n1_op_on  ; sub_dev sdevice_op_des.cmd ; sdevice ${OUT}.cmd
VD=1.2  ; VG=1.2  ; OUT=n1_op_hf  ; sub_dev sdevice_op_des.cmd ; sdevice ${OUT}.cmd

echo "### 5. Versiones (barrido de funcion de trabajo WF para optimizar ION/IOFF) ###"
VGSTART=-0.5 ; VGMAX=1.2
for wk in 4.3 4.5 4.7; do
  tag=$(echo $wk|tr -d '.') ; WK=$wk
  VD=0.05 ; OUT=nWF${tag}_idvglin ; sub_dev sdevice_idvg_des.cmd ; sdevice ${OUT}.cmd
  VD=1.0  ; OUT=nWF${tag}_idvgsat ; sub_dev sdevice_idvg_des.cmd ; sdevice ${OUT}.cmd
done

echo "### 6. Exportar malla y campos a ASCII (DF-ISE) para graficas ###"
tdx -dd n1_msh.tdr n1_msh_ex

echo "=== HECHO. Datos en *.plt (curvas) y *.tdr (estructuras). ==="
