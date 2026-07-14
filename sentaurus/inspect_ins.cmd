#-----------------------------------------------------------#
# Simulacion de Dispositivos Electronicos y Fotonicos. Master en Fisica.
# Evaluacion final ordinaria
# Nombre y apellidos: Ali-Salem Amari  (alisalemstd@correo.ugr.es)
# Variante: Fa=2.0 Fd=1.0 Fg=1.5 Ftau=0.8 ; tox=3.5nm ; L=180nm
# Objetivo de diseno: Maximizar ION/IOFF
# Fecha: 2026-06-11
#-----------------------------------------------------------#
# inspect_ins.cmd  - Extraccion de parametros del MOSFET
#   * Tension umbral VT (extrapolacion lineal, max gm)
#   * Transconductancia gm
#   * IOFF, ION, pendiente subumbral SS
# Variante alisalemstd ; adaptado de la plantilla del profesor
#-----------------------------------------------------------#
if { ! [catch {open n@previous@_ins.log w} log_file] } { set fileId stdout }
puts $log_file " ------------------------------------ "
puts $log_file " Parametros extraidos (MOSFET canal-N) "
puts $log_file " ------------------------------------ "

set out_file n@previous@_des
proj_load "${out_file}.plt"

# idvgs = ID(VGS) ;  curva de transferencia
cv_create idvgs "${out_file} Gate OuterVoltage" "${out_file} Drain TotalCurrent"

# 1) VT por interseccion en X de la tangente en el punto de max pendiente
set VT1 [ f_VT1 idvgs ]
puts $log_file "VT (max gm)   = $VT1 V"

# 2) Transconductancia maxima
set gm [ f_gm idvgs ]
puts $log_file "gm (max)      = $gm A/V"

# 3) IOFF e ION
set ioff [ cv_compute "vecmin(<idvgs>)" A A A A ]
set isat [ cv_compute "vecmax(<idvgs>)" A A A A ]
puts $log_file "IOFF          = $ioff A"
puts $log_file "ION           = $isat A"

# 4) Pendiente subumbral SS = 1 / max( d(log10 ID)/dVG )
cv_createWithFormula logcurve "log10(<idvgs>)" A A A A
cv_createWithFormula difflog  "diff(<logcurve>)" A A A A
set sslop [ cv_compute "1/vecmax(<difflog>)" A A A A ]
puts $log_file "SS            = $sslop V/dec"

ft_scalar VT $VT1
ft_scalar gmax $gm
ft_scalar ioff $ioff
ft_scalar ion $isat
ft_scalar ss $sslop
close $log_file
#--------------------------------- FIN --------------------------------------#
