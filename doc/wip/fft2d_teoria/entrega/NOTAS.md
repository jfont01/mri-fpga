# NOTAS del agente fft2d_teoria (PC Ubuntu, 2026-11-29)

Retoma el trabajo del agente de la PC con WSL2 (doc/wip/fft2d_teoria/ del repo, NOTAS del 2026-11-20).

## Lugar de trabajo
- /home/jfont/mri-fpga-wip/fft2d_teoria/
  - repo/: clon de /home/jfont/Desktop/mri-fpga, rama new-IT, HEAD 453a7fe. core.fileMode false.
    venv: symlink a la de Julian.
  - scripts/: copia de doc/wip/fft2d_teoria/scripts (s1..s5 + cpp/core_timing.cpp).
  - gen/: copia de doc/wip/fft2d_teoria/gen (wrapper.v.in del agente anterior).

## Hecho
- [x] Clon y copia de scripts.

## Pendiente
- Leer docs; recorrer s1..s5 con --repo; diseno_fft2d.md; modulo corner_turn; parche; informe.
- [x] Lectura de docs (estado, 02, hallazgos, teoria_fft, 03, 04 4.8/4.10, 05 5.7, 07, diseno_unfold_cordic,
      datasets 3) y de fft2d.hpp, fft1d_r22sdf.v, unfold.v (estilo de guardas), wrappers de unfold.
- [x] s1..s5 recorridos con --repo del clon: s1, s2, s4, s5 identicos a las salidas del agente anterior;
      s3 igual salvo ruido de 1e-16 (numpy distinto). Salidas en run/.
- Observaciones propias:
  * Con K0 = 0 (disparo en la primera muestra de la ultima fila) el adelanto del lector es 1023: la
    misma direccion nunca se lee y escribe en el mismo ciclo. La regla "A antes que B" solo se usa
    con K0 = N1 - 1 (adelanto 0). Igual conviene que la memoria sea read-first (por si acaso / test).
  * run_regression_synth no tiene limites de URAM (solo WNS/LUT/FF/DSP/BRAM; claves desconocidas en
    "limits" se ignoran en silencio). Hace falta tocar regression_common.py + run_regression_synth/impl.
  * run_xsim.tcl: xvlog -sv -f flist + xelab sin -L: con XPM habria que agregar -L xpm. Memoria
    inferida (ram_style = "ultra") es lo que simula con el flujo del repo sin tocar nada.
- Plan del RTL corner_turn (decidido, 2026-11-29):
  * generador generico por tabla: W_j(s) bit i = s[SRC_j[i]] ^ X_j[i], fase j mod PERIOD (A: 19, B: 4, B+shift: 8);
    ADDR_MODE 0 = A (rotacion, recomendada), 1 = B, 2 = B + fftshift.
  * escritor: i_valid -> gen(w_phase, w_cnt) -> reg (wa_q, mitad, dato duplicado, BWE 8 columnas de NB/2) -> mem
  * lector: disparo con i_valid && w_cnt == (N2-1)*N1 + K0; r_phase = w_phase + 1; un registro de direccion;
    lectura read-first; RD_LAT etapas con CE por valid (estilo XPM); mux de mitad + registro de salida.
    LATENCIA disparo -> o_valid = RD_LAT + 2 (convencion de la FFT).
  * o_err (pulso, registrado): RAW (lector en la bobina que se escribe y Q(r_cnt) >= w_cnt) | disparo con lector ocupado.
  * i_rst sincrono (contadores, fases, valids); datos y memoria sin reset.
  * MEM_IMPL 0 = inferida (ram_style ultra, estilo xpm_memory.sv 2024.2), 1 = xpm_memory_sdpram (fallback).
  * Margen RAW en B: min_x (x*N2 + N2 + K0 - br(x^f)) >= 1 (falla con N1 > ~4 N2 y K0 = 0): guarda en elaboracion.
- [x] s6_corner_turn.py (scripts/, salida s6_corner_turn.salida.txt): tablas == Q^j (periodos 19/4/8 en
      1024x512), formulas de margen RAW/WAR == flancos, B necesita K0 > 0 si N1 >= 4 N2 (peor x = 1:
      2 N2 + K0 - N1/2), pipeline ciclo a ciclo 86 casos chicos OK (LAT = RD_LAT + 2), sin burbujas,
      reset, o_err == lecturas viejas exacto.
- [x] RTL corner_turn.v + tb.sv + gtest/sim/vm chicos verdes (16 casos); err_64x32 pasado a BAD_COIL 1 (con la bobina 0 la lectura vieja es memoria sin escribir: 0 en el modelo/URAM, X en XSim).
- [x] vm 19/19 (incluidos full_a 2,1 M ciclos, full_bs_cont, full_a_k0max; XSim ~660 MB, 25-35 s cada uno).
- [x] MEM_IMPL = 1 (XPM) a mano con -L xpm (xpm_check/run_xpm.sh): 8 casos identicos a expected (incl. full_a, full_a_k0max).
- [x] Wrappers synth/impl (gen/wrapper.v.in) elaboran en XSim (6 configuraciones); guardas cortan (RTL y C++).
- [x] Infra: URAM en parse_utilization_report + MIN_URAM/MAX_URAM en synth e impl (probado con metricas falsas).
- [x] JSON synth (5 casos) e impl (2), --list-cases OK. NO corridos.
- [x] Mutantes (mutants/run_mutants.py, salida mutants/mutants.salida.txt): 13/13 detectados; "EQUIV: etapas
      sin enable" no detectado (equivalente, bien). El "EQUIV: mitad = bit alto en los DOS puertos" salio
      detectado: BUG DEL MUTANTE, solo cambiaba el escritor (el reemplazo tocaba r_wa/r_wh y no r_ra/r_rh).
      Corregido (lista de reemplazos por mutante, los dos puertos) y renombrado el viejo como "solo el
      escritor"; corrida aparte con filtro "mitad" (mutants_mitad.salida.txt).
- [x] s7_cruce_cpp.py: Python s6 == C++ ciclo a ciclo en 14 casos chicos. diseno_fft2d.md escrito (borrador).

## 2026-12-05 (retomado despues del corte por limite de uso y reinicio de la PC)
- HEAD de Julian ahora 8e8b0eb (entro d91b596: cast.v, run_xsim.tcl, fft1d_r2.hpp, .gitignore). Nada de
  eso toca mis archivos (git diff --stat 453a7fe..8e8b0eb -- model scripts/python modules/corner_turn vacio).
- Pedido del coordinador: dos parches (a) corner_turn + model/corner_turn_theory.py, (b) infra URAM;
  probarlos en repo_check (clon limpio de 8e8b0eb); entrega/ con doc, notas, scripts, salidas y parches.
- Comentarios del RTL/C++ apuntan ahora a model/corner_turn_theory.py y doc/diseno_fft2d.md (borrador).
- [x] Mutantes "mitad" (mutants_mitad.salida.txt): lector solo, escritor solo y banda lateral detectados;
      EQUIV en los dos puertos NO detectado (== OK). Total: 16 mutantes, 14 detectados, 2 equivalentes no.
- [x] Parches en entrega/: corner_turn.patch (16 archivos nuevos, 100644, LF) e infra_uram.patch (3 archivos LF).
      git apply --check OK por separado y en orden; aviso inofensivo "new blank line at EOF" en corner_turn_vars.sh
      (autogenerado por create_module, igual que cordic_mag_vars.sh).
- [x] repo_check (8e8b0eb + los dos parches): gtest 19/19 (171 tests), sim 19/19, vm 19/19 (5 308 298 vectores,
      0 errores), corner_turn_theory.py --vectors == OK (83 chequeos), XPM a mano 7 casos, wrappers elaboran (6),
      --list-cases synth 5 / impl 2, limites de URAM con metricas falsas OK.
