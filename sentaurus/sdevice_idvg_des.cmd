* =====================================================================
* Simulacion de Dispositivos Electronicos y Fotonicos. Master en Fisica.
* Evaluacion final ordinaria
* Nombre y apellidos: Ali-Salem Amari  (alisalemstd@correo.ugr.es)
* Variante: Fa=2.0 Fd=1.0 Fg=1.5 Ftau=0.8 ; tox=3.5nm ; L=180nm
* Objetivo de diseno: Maximizar ION/IOFF
* Fecha: 2026-06-11
* ---------------------------------------------------------------------
* SDEVICE: barrido ID-VG  (VD fijo, VG: 0 -> Vgmax)
* =====================================================================

Electrode {
   { name="Source" voltage=0.0 }
   { name="Drain"  voltage=0.0 }
   { name="Gate"   voltage=0.0  WorkFunction=@WK@ }
   { name="Bulk"   voltage=0.0 }
}

File {
   Grid      = "@grid@"
   Plot      = "@tdrdat@"
   Current   = "@plot@"
   Output    = "@log@"
   Parameter = "@parameter@"
}

Physics {
   Mobility( DopingDep HighFieldSaturation Enormal )
   EffectiveIntrinsicDensity( OldSlotboom )
   Recombination( SRH(DopingDep) )
   Temperature = 300
}

Plot {
   eDensity hDensity
   eCurrent/Vector hCurrent/Vector TotalCurrent/Vector
   eMobility hMobility
   ElectricField/Vector Potential SpaceCharge
   eQuasiFermi hQuasiFermi
   Doping DonorConcentration AcceptorConcentration
   ConductionBand ValenceBand
   SRH
}

Math {
   -CheckUndefinedModels
   Number_Of_Threads = 4
   Extrapolate
   Derivatives
   RelErrControl
   Digits = 5
   ErRef(electron) = 1.e10
   ErRef(hole)     = 1.e10
   Notdamped = 50
   Iterations = 20
   Method = ParDiSo
   NaturalBoxMethod
}

Solve {
   * --- Estado inicial ---
   NewCurrentPrefix = "init_"
   Coupled( Iterations=150 ){ Poisson }
   Coupled{ Poisson Electron Hole }

   * --- Rampa de VD hasta el valor de trabajo ---
   Quasistationary(
      InitialStep=1e-2 Increment=1.3
      MinStep=1e-6 MaxStep=0.1
      Goal{ Name="Drain" Voltage=@Vd@ }
   ){ Coupled{ Poisson Electron Hole } }

   * --- Rampa de VG hasta el inicio del barrido (sin guardar) ---
   Quasistationary(
      InitialStep=1e-2 Increment=1.3
      MinStep=1e-6 MaxStep=0.1
      Goal{ Name="Gate" Voltage=@Vgstart@ }
   ){ Coupled{ Poisson Electron Hole } }

   * --- Barrido de VG: Vgstart -> Vgmax (guardando ID-VG) ---
   NewCurrentPrefix = ""
   Quasistationary(
      InitialStep=1e-3 Increment=1.2
      MinStep=1e-7 MaxStep=0.02
      Goal{ Name="Gate" Voltage=@Vgmax@ }
   ){ Coupled{ Poisson Electron Hole }
      CurrentPlot( Time=(Range=(0 1) Intervals=170) )
   }
}
* ------------------------------- FIN ---------------------------------
