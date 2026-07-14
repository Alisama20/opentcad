; =====================================================================
; Simulacion de Dispositivos Electronicos y Fotonicos. Master en Fisica.
; Evaluacion final ordinaria
; Nombre y apellidos: Ali-Salem Amari  (alisalemstd@correo.ugr.es)
; Variante: Fa=2.0  Fd=1.0  Fg=1.5  Ftau=0.8 ; tox=3.5nm ; L=180nm
; Objetivo de diseno: Maximizar ION/IOFF
; Fecha: 2026-06-11
; ---------------------------------------------------------------------
; SDE: Geometria + dopado + mallado del MOSFET canal-N sobre sustrato P
; Unidades: micras (um) y concentraciones en cm^-3
; =====================================================================

(sde:clear)

; ----- (1) PARAMETROS ------------------------------------------------
(define Lg   @Lg@)      ; Longitud de canal (separacion union metalurgica S-canal y canal-D) [um]
(define tox  @tox@)     ; Espesor de oxido de puerta [um]
(define Xj   @Xj@)      ; Profundidad de las uniones fuente/drenador [um]
(define Lsd  0.20)      ; Longitud lateral de fuente y drenador [um]
(define Hsub 0.50)      ; Profundidad del sustrato (cuerpo) [um]

(define Na   @Na@)      ; Dopado del sustrato P (Boro)            [cm^-3]  (= 5e16 * Fa)
(define Nsd  @Nsd@)     ; Dopado N+ de fuente/drenador (Fosforo)  [cm^-3]  (= 5e18 * Fd)

; Factor de malla Fg=1.5 (refinado cerca de la interfaz Si/SiO2): malla 1.5x mas fina
(define Fg   1.5)

; Coordenadas en X (lateral, a lo largo del canal)
(define xS1 0.0)            ; borde izquierdo (fuente)
(define xS2 Lsd)           ; union fuente-canal
(define xD1 (+ Lsd Lg))     ; union canal-drenador
(define xD2 (+ (* 2 Lsd) Lg)) ; borde derecho (drenador)

; Coordenadas en Y (vertical, +Y hacia el interior del sustrato; oxido en Y<0)
(define yTop 0.0)          ; interfaz Si/SiO2 (superficie del silicio)
(define yBot Hsub)         ; fondo del sustrato
(define yOx (* -1 tox))    ; cara superior del oxido (puerta)

; ----- (2) ESTRUCTURA ------------------------------------------------
(sdegeo:set-default-boolean "ABA")  ; lo nuevo reemplaza a lo viejo

; Sustrato de silicio (todo el bloque)
(sdegeo:create-rectangle (position xS1 yTop 0.0) (position xD2 yBot 0.0) "Silicon" "R.Sub")

; Oxido de puerta (solo sobre el canal)
(sdegeo:create-rectangle (position xS2 yTop 0.0) (position xD1 yOx 0.0) "SiO2" "R.Oxide")

; ----- (3) CONTACTOS -------------------------------------------------
; Puerta (G): cara superior del oxido
(sdegeo:define-contact-set "Gate" 4.0 (color:rgb 1.0 0.0 0.0) "##")
(sdegeo:define-2d-contact (find-edge-id (position (* 0.5 (+ xS2 xD1)) yOx 0.0)) "Gate")

; Fuente (S): superficie de silicio expuesta sobre la fuente
(sdegeo:define-contact-set "Source" 4.0 (color:rgb 0.0 0.0 1.0) "##")
(sdegeo:define-2d-contact (find-edge-id (position (* 0.5 (+ xS1 xS2)) yTop 0.0)) "Source")

; Drenador (D): superficie de silicio expuesta sobre el drenador
(sdegeo:define-contact-set "Drain" 4.0 (color:rgb 0.0 1.0 0.0) "##")
(sdegeo:define-2d-contact (find-edge-id (position (* 0.5 (+ xD1 xD2)) yTop 0.0)) "Drain")

; Substrato/Bulk (B): fondo del silicio
(sdegeo:define-contact-set "Bulk" 4.0 (color:rgb 1.0 1.0 0.0) "##")
(sdegeo:define-2d-contact (find-edge-id (position (* 0.5 (+ xS1 xD2)) yBot 0.0)) "Bulk")

; ----- (4) DOPADO ----------------------------------------------------
; Sustrato P (Boro) en todo el silicio
(sdedr:define-constant-profile "Prof.Sub" "BoronActiveConcentration" Na)
(sdedr:define-constant-profile-material "Place.Sub" "Prof.Sub" "Silicon")

; Fuente N+ (Fosforo)
(sdedr:define-constant-profile "Prof.S" "PhosphorusActiveConcentration" Nsd)
(sdedr:define-refeval-window "Win.S" "Rectangle" (position xS1 yTop 0.0) (position xS2 Xj 0.0))
(sdedr:define-constant-profile-placement "Place.S" "Prof.S" "Win.S")

; Drenador N+ (Fosforo)
(sdedr:define-constant-profile "Prof.D" "PhosphorusActiveConcentration" Nsd)
(sdedr:define-refeval-window "Win.D" "Rectangle" (position xD1 yTop 0.0) (position xD2 Xj 0.0))
(sdedr:define-constant-profile-placement "Place.D" "Prof.D" "Win.D")

; ----- (5) MALLADO ---------------------------------------------------
; Malla global del silicio
(sdedr:define-refinement-size "Ref.Si" 0.03 0.03 0.01 0.01)
(sdedr:define-refinement-material "Place.RefSi" "Ref.Si" "Silicon")

; Refinado fuerte cerca de la interfaz Si/SiO2 y canal (factor Fg)
; Tamano base 5nm lateral / 1nm vertical, dividido por Fg
(sdedr:define-refinement-window "Win.Chan" "Rectangle"
   (position (- xS2 0.02) yTop 0.0) (position (+ xD1 0.02) 0.06 0.0))
(sdedr:define-refinement-size "Ref.Chan"
   (/ 0.005 Fg) (/ 0.003 Fg) (/ 0.002 Fg) (/ 0.0005 Fg))
(sdedr:define-refinement-placement "Place.Chan" "Ref.Chan" "Win.Chan")

; Refinado adicional muy fino justo en la interfaz (primeros 10 nm de Si)
(sdedr:define-refinement-window "Win.Int" "Rectangle"
   (position xS1 yTop 0.0) (position xD2 0.01 0.0))
(sdedr:define-refinement-size "Ref.Int"
   (/ 0.01 Fg) (/ 0.001 Fg) (/ 0.005 Fg) (/ 0.0005 Fg))
(sdedr:define-refinement-placement "Place.Int" "Ref.Int" "Win.Int")

; Refinado cerca de la union del drenador (campo electrico maximo)
(sdedr:define-refinement-window "Win.Drn" "Rectangle"
   (position (- xD1 0.03) yTop 0.0) (position (+ xD1 0.03) (+ Xj 0.03) 0.0))
(sdedr:define-refinement-size "Ref.Drn" 0.004 0.004 0.001 0.001)
(sdedr:define-refinement-placement "Place.Drn" "Ref.Drn" "Win.Drn")

; Malla fina en el oxido (varios puntos a traves de tox)
(sdedr:define-refinement-window "Win.Ox" "Rectangle"
   (position xS2 yTop 0.0) (position xD1 yOx 0.0))
(sdedr:define-refinement-size "Ref.Ox" 0.005 (/ tox 6.0) 0.002 (/ tox 12.0))
(sdedr:define-refinement-placement "Place.Ox" "Ref.Ox" "Win.Ox")
(sdedr:define-refinement-function "Ref.Ox" "MaxLenInt" "SiO2" "Silicon" 0.0005 1.4)

; ----- (6) GUARDAR Y CONSTRUIR MALLA ---------------------------------
(sde:assign-material-and-region-names (get-body-list))
(sdeio:save-tdr-bnd (get-body-list) "n@node@_bnd.tdr")
(display "Geometria y dopado definidos\n")
(sdedr:write-cmd-file "n@node@_msh.cmd")
(system:command "snmesh -w 4 n@node@_msh")
; ------------------------------- FIN ---------------------------------
