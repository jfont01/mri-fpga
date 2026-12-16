# Estado y roadmap

*Parte de la bitácora de la tesis. Índice general: [bitacora.md](bitacora.md).*

*Última actualización: 2026-12-15 (mapas: población completa, 394 cortes, y propuesta de máscara con la componente del máximo, H43; plan antes de la placa y especificación de las FIFO de frontera, [07 §5.1](07_integracion.md); las dos cosas esperan la aprobación de Julián). Antes, 2026-12-13 (pasos 3 y 4 de la FFT 2D, `i_rst` en `unfold` y el Makefile commiteados hasta `819243c`; **`fft2d` implementada a 200 MHz**, WNS +0,362 ns; mapas de sensibilidad: teoría y estudio con fastMRI, RSS con máscara, H42). El "Cómo retomar" de abajo es del 2026-11-29.* **Este es el archivo que se actualiza siempre**: cada vez que se cierra una tarea, una decisión o un resultado, se marca acá (y el detalle va al archivo de la sección que corresponda).

Marcas: ✅ hecho y verificado · 🟡 estimado o provisorio (cuenta en papel, fantoma, NumPy ideal) · ⏳ pendiente · — no aplica.

## Cómo retomar (2026-11-29, de la PC con Ubuntu a la de WSL2)

**Dónde quedó:** rama `new-IT`, último commit `d91b596` (más este traspaso de la bitácora).
- **D2 cerrado:** `unfold` y `cordic_mag` con modelo, RTL, regresión e **implementación a 200 MHz** (WNS +0,77 a +2,82 ns; [05 §5.6](05_verificacion.md)).
- **Integrado:** casos `small` / `g0` de `unfold`, las dos guardas de `cast.v` (NB_OUT ≤ NB_IN + 2 y NBF_OUT ≤ NBF_IN, con auditoría), `run_xsim.tcl` con twiddles por etapa (`fft1d_r2sdf` vm 12/12), `enum` de `fft1d_r2`, `datasets/` en el `.gitignore`.
- **H32 cerrado:** tablas de §4.8–4.11 rehechas con convergente; ninguna conclusión cambia.
- **Datos reales arrancados:** acceso a fastMRI aprobado; plan acordado ([datasets_reales §9](datasets_reales.md)); bajando ~25 archivos de *brain val* en la PC con Ubuntu; primer número: σ ≈ 8 LSB en la virtual que decide → 16 bits de entrada alcanzarían (2 cortes). Traspaso: **[wip/datos_reales/README.md](wip/datos_reales/README.md)**.

**Lo que quedó corriendo en la PC con Ubuntu** (no está en el repo):
- **El agente de la FFT 2D** (diseño F1, F2, … y el módulo `corner_turn` para sintetizar) en `/home/jfont/mri-fpga-wip/fft2d_teoria/` de la PC con Ubuntu, lanzado desde la sesión de Claude Code de esa PC. Si esa sesión se cierra, el agente se corta; su `NOTAS.md` permite retomarlo (pedido: [wip/prompts/fft2d_teoria.md](wip/prompts/fft2d_teoria.md)). Sus resultados se traen la próxima vez que se use la PC con Ubuntu (copiarlos a `doc/wip/fft2d_teoria/` y hacer `push`).
- **La descarga** de *brain val* en `datasets/fastmri/` de esa PC.

**Próximos pasos (en la PC con WSL2):**
1. Bajar el mismo subconjunto (o copiarlo): [wip/datos_reales/README.md](wip/datos_reales/README.md).
2. Estudio de ruido en los ~25 archivos → decisión de 16 o 18 bits de entrada (§4.4).
3. Pasar los scripts de `wip/datos_reales/scripts/` a `model/` por parche, con el preprocesamiento completo (blanqueo, compresión a 8, *zero-padding*, Af = 2, normalización por bobina y Q1.15).
4. Máscaras 801 / 384 con datos reales; después la cadena completa (mapas, λ, U'', g, SNR).
5. Pendientes chicos: el vm de `fft1d_r2` (rutas de Windows en su JSON, de la época de MSYS); la revisión del diseño de la FFT 2D cuando vuelva el agente.

**Prompt para el chat nuevo (PC con WSL2):**

```
Leé CLAUDE.md, doc/estado.md (sobre todo "Cómo retomar"), doc/datasets_reales.md §9 y
doc/wip/datos_reales/README.md. Venimos de la PC con Ubuntu (2026-11-29), último commit d91b596.

Seguimos con los datos reales de fastMRI. Ya está acordado el plan (datasets_reales §9): brain
multicoil val, ~25 archivos con >= 8 bobinas, sobremuestreo del RO mantenido (768 -> 1024),
blanqueo + SVD a 8 virtuales, mapas RSS y de referencia, orden ruido -> mascaras -> cadena.
Los links de fastMRI los tengo en el mail; los guardo en ~/fastmri_links/ (fuera del repo, no van a git).

1. Antes que nada: cargá el entorno, chequeá git status y que el venv tenga h5py. Decime cuánto
   espacio libre hay para datasets/fastmri/ (unos 20 GB).
2. Bajá el subconjunto con doc/wip/datos_reales/scripts/fetch_fastmri_subset.py (los mismos cupos
   que en Ubuntu: T2=8, FLAIR=8, T1=9) en segundo plano.
3. Mientras baja: proponeme cómo pasar los scripts a model/ (nombres, qué hace cada uno, salidas)
   y el estudio de ruido completo (sigma en LSB de las 8 virtuales por corte, contraste, equipo y
   campo, con y sin sobremuestreo). Teoría antes que código; verificá en NumPy y explicame todo
   en el chat. El código va por parche, verificado en una copia del repo en el scratchpad.

Nada de placa. El agente de la FFT 2D quedó corriendo en la PC con Ubuntu: no lo relances acá.
```

## La cadena completa

```
                      PL, en cada trama (objetivo: 20 fps = 50 ms)
k-space de 8 bobinas ──► IFFT 2D por bobina ──► MAC con U'' (desplegado) ──► CORDIC (magnitud) ──► imagen 1024 × 1024
 (16 bits, de DDR)        (2 núcleos FFT 1D        (8 bobinas → 2 píxeles                         (u16, a DDR)
                           + corner-turn)           verdaderos por píxel plegado)
                      un carril por bloque; la FFT de la trama n + 1 corre mientras se despliega la n:
                      una trama cada 20,97 ms (47,7 tramas/s), latencia ~45 ms, 3 buffers de A_l en la DDR

                      PS (A53), una vez por sesión
mapas de sensibilidad S ──► U = (SᴴS + λI)⁻¹Sᴴ por LDLᴴ ──► U'' (16 bits, con g_l, 2^−E y 1/K_c adentro) ──► DDR (32 MiB)
```

Teoría de cada pieza: [teoria_sense.md](teoria_sense.md) (SENSE y el cálculo de U), [teoria_fft.md](teoria_fft.md) (R2²SDF, IFFT, 2D y arquitecturas comparadas), [teoria_cordic.md](teoria_cordic.md).

## Tabla de estado por bloque

| Bloque | Teoría / estudio | Modelo C++ | RTL | Síntesis e impl. | En placa | Dónde está el detalle |
|---|---|---|---|---|---|---|
| **Núcleo FFT 1D R2²SDF** (N = 1024 y 512, 20/18/16) | ✅ | ✅ bit-exacto (+ Python vectorizado) | ✅ | ✅ 200 MHz: +0,903 ns (784), +0,468 ns (801) y +0,540 ns (384, N = 512), 16 DSP | ⏳ | [03](03_fft_r22sdf.md), [04](04_precision.md), [05](05_verificacion.md) |
| **Redondeo convergente** (`ROUND_CONV`) | ✅ | ✅ | ✅ | ✅ cuesta 0,10–0,15 ns y ~15 LUT | — | [04 §4.6](04_precision.md), [05 §5.6](05_verificacion.md) |
| **FFT 2D** (dos núcleos + memoria entre pasadas) | ✅ diseño F1–F10 decidido (2026-12-06) | ✅ ciclo a ciclo **con el `corner_turn`** (2026-12-06): mismos datos que con la memoria ideal en los 28 casos, latencia 524 845; tamaño completo con 0 diferencias ([05 §5.7](05_verificacion.md)); commit `933287e` | ✅ `fft2d.v` con `i_rst` (2026-12-06): vm 35/35, incluidos 3 casos de reset y el tamaño completo; mutaciones del reset 6/7 (+1 equivalente); commit `0f399d0` | ✅ 200 MHz (2026-12-13): WNS +0,362 ns, Fmax 215,6 MHz, 64 URAM, 32 DSP, 0 BRAM, 5680 LUT, 2385 FF | ⏳ | [03 §3.8](03_fft_r22sdf.md), [05 §5.7](05_verificacion.md) |
| **Memoria y *corner-turn*** (URAM o DDR por bloques; cantidad de carriles) | ✅ decidido (F1, F2, F4, F6, 2026-12-06): un carril, in situ en las 64 URAM, generador A | ✅ `corner_turn` (gtest 19 casos / 171 tests) | ✅ `corner_turn` in situ en URAM: sim y vm 19/19 (3 de tamaño completo), XPM 7/7, mutantes 14/14 + 2 equivalentes; en el repo desde `1930fcc` | ✅ 200 MHz con cascada de 16: WNS +1,587 ns, 301 LUT, 393 FF, 64 URAM (H40, [05 §5.9](05_verificacion.md)). Default 16 en el RTL desde `e65a8fd` | ⏳ | [diseno_fft2d.md](diseno_fft2d.md), [02](02_arquitectura.md), [07](07_integracion.md) |
| **Mapas de sensibilidad** (PS) | 🟡 RSS del centro con máscara: 4 cortes (2026-12-13, H42) y población completa de 394 cortes (2026-12-15, H43); propuesta τ = 0,05, componente del máximo, d = 16, c = 24; ⏳ aprobación de Julián y código en `model/` | ⏳ | — (software) | — | ⏳ | [teoria_sense §6](teoria_sense.md) |
| **Cálculo de U** (PS: LDLᴴ, Tikhonov, escalas, buffer) | ✅ con el fantoma | ✅ `modules/ps_sense`, bit a bit con `unfold_ref.py`: regresión de 18 casos + 2 de 1024 × 1024, en la PC y en el A53 (qemu) | — (software) | — | ⏳ tiempo en el A53 | [04 §4.10](04_precision.md), [05 §5.8](05_verificacion.md), [teoria_sense](teoria_sense.md) |
| **MAC de desplegado** | ✅ con el fantoma; anchos de D2 ✅ (§4.13) | ✅ `unfold.hpp` + regresión (18 casos, 201 tests, punta a punta con `cordic_mag` y el fantoma), aplicado el 2026-11-19 (D2) | ✅ un carril, vm 18/18 (20/20 con `small` y `g0`, 2026-11-29); commiteado en `2c91b4b` (2026-11-20) | ✅ 200 MHz: WNS +1,032 ns (*half-up*) y +0,768 ns (convergente), 8 DSP con el acumulador adentro, ~500–600 LUT (2026-11-29) | ⏳ | [04 §4.9, §4.13](04_precision.md), [diseño D2](diseno_unfold_cordic.md) |
| **CORDIC de magnitud** | ✅ n = 12, G = 5; anchos ✅ (§4.13) | ✅ `cordic_mag.hpp` y su regresión (gtest 12 casos / 96 tests, sim 12/12; 2026-11-18) | ✅ vm 12/12; commiteado en `ddf9b72` (2026-11-20) | ✅ 200 MHz: WNS +2,824 ns (*half-up*) y +2,743 ns (convergente), 0 DSP, 500 LUT, 635 FF (2026-11-29) | ⏳ | [04 §4.11, §4.13](04_precision.md), [teoria_cordic](teoria_cordic.md), [diseño D2](diseno_unfold_cordic.md) |
| **Reordenamiento de la imagen de salida** (bit-reversed en x y p) | 🟡 | — | ⏳ | ⏳ | ⏳ | [04 §4.11](04_precision.md) |
| **Integración PS–PL** (DMA, AXI, DDR, Vivado, Vitis) | 🟡 cuentas | — | ⏳ wrappers | ⏳ | 🟡 loopback v0 y 1 puerto medido | [07](07_integracion.md) |
| **Validación con datos reales** (fastMRI) | 🟡 acceso aprobado; plan acordado (2026-11-29, [datasets_reales §9](datasets_reales.md)); 25 archivos de brain val bajados en la PC con Ubuntu (12 GB, [datasets_reales §9.1](datasets_reales.md)); estudio de ruido en 394 cortes: peor σ = 3,40 LSB → **16 bits de entrada alcanzan** (H38) | — | — | — | — | [datasets_reales §9](datasets_reales.md), [04 §4.4, §4.8](04_precision.md) |
| **Documento de la tesis** | 🟡 la bitácora es la base | — | — | — | — | esta carpeta |

## Desglose de tareas por bloque

### Núcleo FFT 1D R2²SDF

- [x] RTL R2²SDF con N potencia de 2; con log₂N impar, etapa radix-2 final (`fft1d_r22sdf_tail`).
- [x] Formatos independientes (datapath, twiddles, puertos), `SCALE_MASK`, `INVERSE`, `CMUL_PIPE`, `ROUND_CONV`.
- [x] Modelo C++ bit-exacto y modelo Python vectorizado, los dos bit a bit iguales al RTL.
- [x] Regresión: gtest 102 corridas, sim y vm 51 casos (incluye tramas con huecos entre ellas).
- [x] Síntesis e implementación a 200 MHz con las máscaras 784, 801 y 384.
- [x] **`ROUND_CONV = 1` por default** (entrega 4, 2026-11-15): verificada (gtest, sim, vm y controles cruzados contra los gemelos).
- [ ] Tolerancia del gtest igual a la cota B (§4.7), en vez del `5e-3` fijo.
- [ ] Caso de gtest con espectro tipo k-space (pocas muestras grandes y muchas chicas).
- [ ] Wrapper AXI-Stream para la placa: el núcleo no tiene *backpressure* y exige N muestras seguidas por trama ([07 §5](07_integracion.md)). **🟡 2026-12-15:** especificación ciclo a ciclo de `row_fifo` y `out_fifo` ([07 §5.1](07_integracion.md)), verificada con una referencia en Python; ⏳ que Julián la apruebe para pasar a modelo C++, RTL y regresión.
- [x] Decidir si la máscara pasa a ser configurable en tiempo de ejecución (con fastMRI). **2026-12-06: no hace falta**: 801 / 384 fijas y la regla B de g_l absorbe lo que varía con los datos ([datasets_reales §9.4](datasets_reales.md)).
- [ ] (Opcional) v1_1 a 250 MHz.

### FFT 2D

- [x] Convenciones y referencia NumPy (§3.8): pasada 1 por filas (1024), pasada 2 por columnas (512), salida bit-reversed, sin *shifts*.
- [x] IFFT con el mismo núcleo (swap real/imaginaria) y N = 512 con etapa final.
- [x] Modelo C++ ciclo a ciclo con memoria ideal (ping-pong por bobina); regresión de 28 casos (fantoma, imágenes, ida y vuelta).
- [x] Reparto de la escala: máscaras 801 / 384 (provisorias) y la regla "dividir lo justo y al principio" para la ida y vuelta.
- [x] Chequeo de tamaño completo (1024 × 512, 8 bobinas) contra Python: 0 diferencias (con *half-up*).
- [x] Ese mismo chequeo con `ROUND_CONV = 1` (2026-11-18, `fft2d_check_full.py` en un clon de `8449e37` + parche de `cordic_mag`, defaults del C++ y del Python): **0 diferencias en 4 194 304 muestras**, tiempos OK (primer `o_valid` = fórmula 525 857, sin huecos, un `o_last` por bobina), SNR de la imagen 51,12 dB; 23,6 ms por trama con un núcleo por pasada a 200 MHz.
- [x] Decidir la memoria del *corner-turn* y la cantidad de carriles. **Decidido (Julián, 2026-12-06, F1 y F2): un carril por bloque con las fases solapadas y el corner-turn in situ de un carril en las 64 URAM** (módulo `corner_turn`; [02](02_arquitectura.md), presupuesto). Lo que sigue es la historia: *2026-11-19 (H33):* la transpuesta in situ en URAM con dos carriles y dos bancos por paridad está verificada en NumPy (rotación / permutación de bits de la dirección, 0 conflictos); Claude la recomienda porque no agrega tráfico a la DDR ([02](02_arquitectura.md), estrategia 1). A decidir con Julián. Una bobina (2 MiB) entra justo en las 64 URAM, pero un ping-pong de bobinas completas (4 MiB) no: transpuesta *in situ*, por bloques o en DDR ([02](02_arquitectura.md), estrategia 1).
- [ ] Revisar `modules/tile_transpose` (2026-08-05), candidato para el *corner-turn* que la bitácora no mencionaba: transpuesta por tiles en BRAM con ping-pong; la dirección de lectura es un intercambio de bits del contador. Tiene RTL, modelo y wrappers, pero su JSON de regresión está vacío (0 casos) y no hay `build/`. Ojo: los puertos son de `2*NB_SAMPLE` bits con `NB_SAMPLE = 32` descrito como "{imag, real} de 16 bits": confirmar si van dos muestras por palabra.
- [x] Diseño del RTL de la FFT 2D ([diseno_fft2d.md](diseno_fft2d.md), F1–F10, agente, 2026-11-29/12-05). Explicado decisión por decisión y **las 8 preguntas de su §8 cerradas por Julián (2026-12-06)**.
- [x] Módulo de prueba `corner_turn` (corner-turn in situ en las 64 URAM, 2 muestras por palabra): modelo, RTL, gtest/sim/vm verdes en un clon limpio de `8e8b0eb`. Parches en [wip/fft2d_teoria/entrega/](wip/fft2d_teoria/entrega/) (`corner_turn.patch`; `infra_uram.patch` aparte: límites de URAM en los runners de síntesis e implementación). Aplicado (`1930fcc`), sintetizado e implementado por Julián (2026-12-06; cascada: H40). Default `CASCADE_HEIGHT = 16` en `e65a8fd` (faltaba en `1930fcc`). Nota: el wrapper de síntesis e implementación de `corner_turn` sigue con default 0, pero todos los casos del JSON lo fijan.
- [x] Modelo ciclo a ciclo de la `fft2d` con `corner_turn` en vez del ping-pong ideal ([diseno_fft2d](diseno_fft2d.md) §9, paso 3). **Hecho el 2026-12-06** ([05 §5.7](05_verificacion.md)): registro en cada frontera, `o_err` como puerto, `FFT2D_CT_RD_LAT` / `FFT2D_CT_K0`, 3 casos nuevos; gtest 240/240, sim 31/31, los 28 casos con las mismas muestras, tamaño completo 0 diferencias, mutaciones 8/10 (las 2 que quedan son equivalentes). Aplicado por Julián; ⏳ commit.
- [x] RTL: dos núcleos (uno por pasada) + `corner_turn` (paso 4, abajo). La FIFO de entrada de 2 filas pasó al wrapper: `row_fifo` ([07 §5.1](07_integracion.md), ⏳).
- [x] RTL de la `fft2d` y su vm (paso 4, **2026-12-06**, [05 §5.7](05_verificacion.md)): `fft2d.v` (interfaz del modelo; la FIFO de 2 filas va en el wrapper AXI-Stream), `i_rst` en el RTL y en el modelo del núcleo 1D, casos `RST_CYCLE` y uno de tamaño completo. vm 35/35, gtest 46/46 + 1D 102/102, sim 35/35; vectores del 1D idénticos; mutaciones del reset RTL 6/7 y modelo 7/8 (el que queda es equivalente, H41). Infraestructura: `run_xsim.tcl` con `TW_DIR1/2`, `MIN_DSP`, `run_plot_fft2d` con `RST_CYCLE`. ⏳ Julián: aplicar `fft2d_rtl_reset.patch` (sobre el paso 3).
- [x] Síntesis e implementación de la `fft2d` (**2026-12-13**, [05 §5.7](05_verificacion.md)): 200 MHz con WNS +0,362 ns (Fmax 215,6 MHz), 64 URAM, 32 DSP, 0 BRAM, 5680 LUT, 2385 FF. `unfold` con `i_rst` también: +0,978 / +0,845 ns.

### Cálculo de U y mapas (PS)

- [x] Algoritmo: A = SᴴS + λI, A = LDLᴴ sin raíces, U por sustitución; Tikhonov λ = 10⁻⁴; U'' con g_l, 2^−E y 1/K_c adentro; buffer en el orden del stream de la `fft2d` (§4.10). Referencia: `model/unfold_ref.py`.
- [x] `unfold_ref.py` a C++ (`modules/ps_sense/cpp/ps_sense.{hpp,cpp}`, 2026-11-15): 19 casos bit a bit (U, d, E, buffer), incluido 1024 × 1024, en la PC y en el A53 con qemu (§5.8). Compila bare-metal con `aarch64-none-elf-g++`.
- [x] Hallazgo H29: GCC para aarch64 contrae a FMA con `-O2`; hace falta `-ffp-contract=off` (chequeado en ejecución).
- [x] Infraestructura del código del PS (2026-11-15): `run_gtest` con vectores de `gen_ps_sense_vectors.py` (18 casos), `Makefile` del módulo (`compile-baremetal`, `compile-a53-linux`, `compile-host`, `run-host`, `run-qemu`, `run-full`), `-ffp-contract=off` en `scripts/Makefile`, plantilla de `create_module` borrada. Todo verde; mutaciones 9/9 (§5.8, §6.4).
- [ ] Integrar `libps_sense.a` en la app de Vitis (bare-metal): flags del compilador, pila, cómo llegan los mapas a la DDR.
- [ ] Medir el tiempo en el A53 (estimado: menos de 1 s para 172 Mflop).
- [x] **Decisión (Julián, 2026-12-05): opción A.** Los mapas son una **entrada** del sistema, calculados en la PC (fastMRI no trae mapas); el PS calcula U'' con `ps_sense`. La PC pasa también los g_l (los genera al cuantizar el k-space) y λ si no queda fijo en el firmware; **D lo calcula el PS** (D = 49 − S − E − F_OUT, con E de `ps_sense`) y lo escribe en el registro de la PL.
- [ ] Mapas de sensibilidad en la PC: algoritmo (RSS del centro o ESPIRiT) y máscara del objeto. **🟡 Teoría y estudio en NumPy (2026-12-13, [teoria_sense §6](teoria_sense.md), H42):** RSS del centro (c = 24, Hann) **con máscara** (τ = 0,05, d = 8) da g ≈ 1 y NRMSE de 2,2 a 5,2 % en 4 cortes, el residuo dominado por fantasmas en PE del dato; sin máscara, g llega a 5–7. **Población completa (2026-12-15, [teoria_sense §6.6](teoria_sense.md), H43):** mediana de NRMSE 3,0 % con cualquier máscara razonable; las colas (NRMSE hasta 40 %, g p99 hasta 8,4) son un solo estudio FLAIR con fantasmas en PE fuertes que la máscara se quedaba. Propuesta: τ = 0,05, **la componente conexa del máximo**, d = 16, c = 24 → g p99 peor 2,51, NRMSE peor 11,4 % (ruido de los cortes de arriba), 4 cortes con corte (≤ 0,08 % de la energía). `model/smaps.py` (22 controles en el *self-test*) y `model/smaps_population_study.py` listos en el scratchpad (copia en `~/mri-fpga-wip/smaps/`), con la regla vieja. ⏳ Que Julián apruebe la regla; después, la componente del máximo en `smaps.py`, el parche y la bitácora.
- [ ] *(Pendiente, para después)* Meter RSS o ESPIRiT en el A53, para que el sistema arme los mapas solo a partir de la calibración.
- [ ] *(Pendiente, para después; pedido de Julián del 2026-12-06: usar la PC lo menos posible)* **Preprocesamiento en el PS:** hoy la PC hace todo el "frente" (leer el `.h5`, Ψ, blanqueo, SVD a 8, relleno, Af, g_l con la regla B, Q1.15) y los mapas. g_l solo no conviene moverlo (necesita la salida de los pasos anteriores): se mueve el frente entero o nada. Costo estimado (no medido): ~1 Gflop por corte para blanqueo + compresión y ~0,4 Gflop para la regla B (8 IFFT 2D en float con el pico de cada etapa), unos segundos por corte en el A53, una vez por sesión, como U''. Dos caminos: (a) con PetaLinux o PYNQ, `fastmri_prep.py` corre casi tal cual en el A53 (NumPy y h5py) y la PC solo copia los `.h5` a la microSD; (b) bare-metal: portar el frente a C++ en `ps_sense` con el Python como referencia (la PC pasa el `.h5` a binario crudo). Alternativa para la regla B sin FFT en el PS: detectores de pico por etapa en el RTL de la FFT y una pasada de calibración con g_l chico (el pico escala lineal). Se decide junto con bare-metal / PetaLinux / PYNQ (riesgos).
- [ ] Elegir λ con datos reales (también regula la amplificación de ruido, el g-factor).

### MAC de desplegado

- [x] Escalas, formato de U'' (16 bits), exponente común por sesión, acumulador de NB_U + 20 bits, suma independiente del orden (§4.9).
- [x] Modelo bit-exacto en Python del MAC + salida + CORDIC (`model/mac_cordic_fxp.py`).
- [x] D2, teoría (2026-11-16, §4.13): P de 36 bits (H31), M de 17 + G = 22 bits (suficiente y mínimo), CORDIC de 23 bits, redondeo *half-up* por defecto con `ROUND_CONV` (el modo mueve la media 0,016 LSB). Decisiones de Julián: dos módulos (`unfold` y `cordic_mag`), modelo rtlsim de un carril, *half-up* + parámetro, corregir antes `mac_cordic_fxp.py`. Diseño y propuesta en **[diseno_unfold_cordic.md](diseno_unfold_cordic.md)**. 2026-11-17: P1–P7 confirmados (P4: D por puerto; el código se muestra en el chat antes de entregarlo) y `modules/cordic_mag` creado. C1–C8 del modelo de `cordic_mag` confirmados; `cpp/cordic_mag.{hpp,cpp}` escritos, verificados contra el Python con un arnés (0 diferencias, 9/9 mutaciones; [diseño D2](diseno_unfold_cordic.md) §4.5) y **aplicados en el repo** (sin commitear). 2026-11-18: generador, estímulo, gtest, tb y JSON de `cordic_mag` hechos por un agente y rechequeados (parche `d2_cordic_mag_paso2.patch`, [diseño D2](diseno_unfold_cordic.md) §5). Aplicado por Julián y verde en su repo. 2026-11-18: diseño del modelo de `unfold` confirmado (U1–U8 con `i_last`, [diseño D2](diseno_unfold_cordic.md) §4.6, decisión 13) y lanzado un agente que lo implementa en una copia. Como la PC se apagaba antes de que terminara, guarda su avance fuera del repo y fuera de /tmp: `/home/jfont/mri-fpga-wip/d2_unfold/` (`wip.patch` sobre 8449e37 + el parche de `cordic_mag`, `base_cordic_mag.patch` y `NOTAS.md` con lo hecho y lo que falta, para que otro agente retome). 2026-11-19: el agente se retomó sobre `480a141` (su avance aplica limpio ahí): modelo, generador, estímulo, gtest, tb y JSON de 18 casos hechos; faltan la corrida completa, sim, punta a punta, mutaciones y el parche final. ⏳ **Próximo paso:** revisar su parche; el modelo C++ de `unfold` (P2, P4; latencia con la convención de la FFT), su generador con `p_to_m` y la prueba punta a punta `unfold` → `cordic_mag` contra `output_stage`.
- [x] D2, paso 1 (2026-11-17): parche de `model/mac_cordic_fxp.py` (`d2_mac_cordic_fxp.patch`, aplicado en `5c614a0`): defaults G = 5 y W_M = W_OUT + 1 + G = 22, `ROUND_CONV_M` y `ROUND_CONV_OUT`, `p_to_m` y `m_to_out` (los dos módulos), docstring con m̂ / K_n y H31; self-test 24/24, mutaciones 9/9, `mac_output_study.py` idéntico antes y después (detalle en [diseño D2](diseno_unfold_cordic.md) §5).
- [x] Modelo C++ y su gtest contra Python (D2, 2026-11-19): `unfold.hpp`, 18 casos, 201 tests, punta a punta con `cordic_mag`.
- [x] RTL de un carril + vm (2026-11-19, commit `2c91b4b`): vm 18/18, mutaciones 11/11.
- [x] ~~RTL con M = 4 (presupuesto: 10,5 ms).~~ **No hace falta (F1, 2026-12-06): un carril alcanza** con las fases solapadas (8T = 20,97 ms, igual que la FFT). *Aclaración (2026-11-18):* en el presupuesto de [02](02_arquitectura.md), M cuenta MAC complejos por ciclo; un carril de `unfold` (P2) hace 2 (una bobina por ciclo, AF = 2), así que M = 4 son **2 carriles**, que leen U'' a 2 × 2 × 4 B × 200 MHz = 3,2 GB/s y A a 1,6 GB/s. Lo mismo con P = 4: 2 núcleos por pasada de la `fft2d`.
- [x] **H32** (hecho el 2026-11-29: tablas de §4.8–4.11 rehechas en convergente, con el *half-up* entre paréntesis; las tablas viejas se reproducen exactas con `ROUND_CONV = 0` y ninguna conclusión cambia): los estudios del fantoma (`fft2d_mask_study.py`, `mac_unfold_study.py`, `mac_output_study.py`) heredan `ROUND_CONV = 1` desde el 2026-11-15 (por el código: `CORE` no lo fija), así que no reproducen sus tablas (§4.8–4.11, *half-up*); corrido y comprobado solo con `mac_output_study.py`. **Decisión de Julián (2026-11-18): rehacer las tablas con convergente** (opción b), porque los números de la tesis tienen que ser los del diseño que se implementa. ⏳ Falta hacerlo: §4.8–4.11 (ya se sabe: imagen 52,01 dB, m̂ complejo 51,12 dB con el fantoma).
- [ ] Cómo traer U'' de la DDR (32 MiB por trama × 20 fps = 640 MiB/s = 671 MB/s) y en qué orden (`pos_coil_a` o `coil_pos_a`). No entra en el chip: BRAM + URAM del XCK26 son 2,88 MiB (DS987 v1.6, *Programmable Logic*, tabla 5: 144 × 36 Kb y 64 × 288 Kb). Se lee entero en cada trama, en secuencia y en el orden en que lo consume el MAC. ⚠ Revisar la opción "guardar S y resolver el 2 × 2 en la PL (16 MiB)" de [02](02_arquitectura.md): S restringido a una posición plegada también son L·Af = 16 complejos, igual que U'' (8 388 608 en los dos casos), así que a igual precisión no ahorra memoria (2026-11-17).
- [x] Síntesis e implementación (`def_l8_af2`, `_conv`; hecho el 2026-11-29, WNS +1,032 / +0,768 ns, 8 DSP: [05 §5.6](05_verificacion.md)). Lo que había que mirar: el *DSP Report* (¿el acumulador entra en el post-sumador con la cascada?) y el camino de la etapa 4 (P → corrimiento de 42 bits → q + c → saturación; el agente estima 3,5–4,5 ns sobre 4,95). Si no cierra: `LATENCY` = 4 con un quinto registro en el modelo.
- [x] Sumar al JSON los casos `small` (NB_A = NB_U = 8, L = 2, NB_M = 12) y `g0` (G = 0, NB_D = 5) que propuso el agente (hecho el 2026-11-29: gtest, sim y vm 20/20): son los únicos que ejercitan el recorte de t (con los defaults es lógica redundante).
- [x] Decidir si `unfold` y `cordic_mag` llevan reset síncrono como el núcleo FFT (`i_rst`). **Decidido (Julián, 2026-12-06, F9): `unfold` sí (limpia el contador de bobinas y los valid), `cordic_mag` no (se vacía solo en 14 ciclos)** ([diseno_fft2d](diseno_fft2d.md) §8).
- [x] `i_rst` en `unfold` (**2026-12-06**, parche `unfold_rst.patch`, ⏳ sin aplicar): borra `r_l` y los valid; la etapa 4 no carga en el ciclo del reset. Los 20 casos de antes con vectores idénticos; 6 casos de vm nuevos (a mitad de una posición y con una posición en vuelo en cada etapa); gtest 26/26, sim 26/26, vm 26/26; mutaciones RTL 6/6 y modelo 6/6 ([diseno_unfold_cordic](diseno_unfold_cordic.md) §5). ⏳ Sintetizar (el CE de la etapa 4 suma una AND).

### CORDIC de magnitud

- [x] Estudio: n = 12 iteraciones, G = 5 bits de guarda, error < 1 LSB; la ganancia 1/K_c va adentro de U'' (§4.11).
- [x] Modelo bit-exacto en Python.
- [x] Modelo C++ y su regresión (2026-11-17/18).
- [x] RTL y vm (2026-11-19, commit `ddf9b72`): vm 12/12, mutaciones 9/9. Estimado: ~23 sumadores efectivos de 23 bits, ~605 FF, 0 DSP.
- [x] Síntesis e implementación a 200 MHz (`n12_g5`, `n12_g5_conv`; hecho el 2026-11-29: WNS +2,824 / +2,743 ns, 0 DSP, [05 §5.6](05_verificacion.md)).

### Integración PS–PL

- [x] v0: DMA en lazo DDR → AXIS FIFO → DDR a 100 MHz, `memcmp` OK.
- [x] Barrido de ancho de banda de un puerto HP: 1586 MB/s (99,1 % del teórico), N½ ≈ 3 KiB, el *flush* de caché es el 19 % del tiempo.
- [ ] 4b: ancho de banda **agregado** con varios puertos HP en paralelo.
- [ ] Verificar a qué velocidad configura la DDR el PS (2400 o 2133 MT/s). **🟡 H30 (2026-11-16): muy probablemente 2133 MT/s (17,07 GB/s).** En los archivos de diseño de v0: el Tcl pide `DDR4_2400R` (controlador a 600 MHz), pero el hwh y lo que escribe el FSBL (`psu_init.c`) dan DPLL = 33,333 MHz × 64 / 2 = 1066,7 MHz, controlador = DPLL / 2 = 533,33 MHz, y con PHY : controlador = 2 : 1 la DRAM queda a 1066,7 MHz. `psu_init.html`: DDR_CTRL pedido 600, real 533,328. Falta: leer `DPLL_CTRL` (0xFD1A002C) y `DDR_CTRL` (0xFD1A0080) en la placa (JTAG, o en el paso 4b) y decidir si se reconfigura el DPLL.
- [ ] v1: núcleo FFT en el datapath (DDR → DMA → FFT → DMA → DDR).
- [ ] FFT 2D en placa, después la cadena completa con el PS calculando U.
- [ ] Medir fps reales y comparar la imagen contra la referencia de Python.
- [ ] **Plan antes de la placa** (2026-12-15; Julián: dejar listo todo lo posible antes de pasar a la placa). En orden:
  1. 🟡 `row_fifo` y `out_fifo` ([07 §5.1](07_integracion.md)): especificación verificada en Python, ⏳ aprobación. Sin *block design* todavía.
  2. *Coil reorder*: falta decidir si con DataMover (PG022) o con el DMA en modo SG, para los 4096 trozos por trama.
  3. Lector de U'' y adaptadores de `unfold` y `cordic_mag`.
  4. Escritor de la imagen (X = x ⊕ 512, Y = p + 512·(1 − a)).
  5. `sense_ctrl` (registros AXI-Lite, arranque, estado y errores).
  6. Simulación del sistema con un modelo de la DDR.
  7. Cadena *golden* con datos reales (fastMRI) de punta a punta, bit a bit.
  8. *Block design* de Vivado e implementación (en batch, por tcl, sin la placa).
  9. Firmware bare-metal.
  10. Empaquetado de los datos para la placa (tramas, U'', g_l, D).
  11. Diseño de la medición 4b.
- [ ] **Demostración como video** (pedido de Julián, 2026-12-05): tramas reales de fastMRI precargadas en la DDR, reconstruidas a 20 fps por la PL y mostradas en un monitor (DisplayPort 1.2a o HDMI 1.4 del KV260, DS986 v1.1) de forma que se vea como un video; por ejemplo, recorrer de ida y vuelta los 16 cortes de un estudio con sus 16 U''. Piezas: *framebuffer* en la DDR, conversión de u16 a 8 bits de gris con ventana y nivel (PS o un bloque chico en la PL; además recorta la mitad central del RO y duplica las filas, porque en la grilla de 1024 los píxeles son de 0,43 × 0,22 mm: [diseno_fft2d](diseno_fft2d.md) F7), salida de video (⏳ confirmar el camino con UG1089 y el esquemático). **Cómo se presenta (en la defensa, grabado, en vivo, al lado de la referencia de fastMRI, etc.) se decide con Julián cuando la cadena esté andando en la placa.** Ojo con el DUA de fastMRI para mostrar o publicar imágenes ([datasets_reales §9](datasets_reales.md)).

### Datos reales (fastMRI)

*2026-11-20: investigación de datasets hecha por un agente (informe en [datasets_reales.md](datasets_reales.md); Claude rechequeó el tamaño de un archivo de mridata, el listado de OCMR en S3 y corrió `verify_noise.py`). Ninguno es 1024 × 1024 nativo; en PE siempre hay zero-padding ≥ ×2. Recomendación: **fastMRI brain multicoil** (principal: crudo, completo, Siemens, readout ×2 sobremuestreado, FLAIR hasta 512 → RO de 1024; fondo de aire para medir ruido, sin pre-scan; DSA y permiso por mail para publicar imágenes); **mridata "NYU machine learning data"** (arranque y respaldo: rodilla, 15 bobinas, completo, hasta 768 × 770, CC BY-NC 4.0, sin registro, ~1,9 GB por archivo); **OCMR** (cine completo, por archivo de ~0,2 GB: película para el tiempo real; probablemente cine segmentado en apnea, no tiempo real). Preprocesamiento: blanqueo con Ψ → compresión SVD a 8 (conmuta con la FFT) → zero-padding a 1024 × 1024 → Af = 2 con una de cada dos líneas (el pliegue coincide con el del hardware, error 7·10⁻¹⁶). El zero-padding no cambia σ en LSB. El ancho de entrada se decide con σ_LSB = σ_k · g_l · 2^15 por bobina, no con el SNR en dB.*

- [x] Decidir si el readout sobremuestreado ×2 se mantiene (640 → 1024) o se recorta (320 → 1024): cambia σ en LSB por 1/√2 (−3 dB). Tiene que representar al sistema real. **Decidido el 2026-11-29: se mantiene** ([datasets_reales §9](datasets_reales.md)).
- [ ] Julián: leer los términos y bajar 2–3 archivos de mridata (uno de 768 × 770); pedir fastMRI brain (DSA) y el permiso para publicar imágenes; elegir 3–5 series `fs`/`sym`/`noa` de OCMR.
- [ ] Conseguir y preprocesar datos *multicoil* (cómo se obtienen, formato, recorte a 1024 × 1024, submuestreo Af = 2).
- [x] Medir el SNR de la adquisición → ancho de entrada 16 o 18 bits (§4.4). **2026-12-05: 16 bits alcanzan** (394 cortes, peor σ = 3,40 LSB, 0,031 dB; H38, [datasets_reales §9.3](datasets_reales.md)). ⏳ Confirmar con Julián.
- [ ] Revisar las máscaras 801 / 384 con datos reales, incluida la saturación interna (dividen casi todo al final). **2026-12-05: saturan en 322 de 394 cortes (H39).** Propuesta: mantener 801 / 384 y bajar g_l de las virtuales que crecerían de más (opción B, [datasets_reales §9.4](datasets_reales.md)); alternativa: máscaras 845 / 168 (S = 9). Población completa (394): las dos sin saturar; margen mínimo B 28,6 dB (pérdida 0,006) contra A 15,7 dB (0,116). **Decidido (Julián, 2026-12-06): B**, implementada en `fastmri_prep.py` (`regla_b_gl.patch`, ⏳ que la aplique Julián). Queda: el efecto en E de U'' (cadena completa).
- [ ] Repetir λ, NB_U y E con mapas reales.

### Documento de la tesis

- [x] Bitácora separada por secciones, con teoría, resultados (cómo se obtuvieron) y trampas.
- [ ] Esqueleto del informe y lista de figuras.
- [ ] Resultados de sistema: fps, recursos totales, calidad de imagen con datos reales.

## Roadmap (orden y dependencias)

1. **Cerrar B y C** (ahora, chico): ✅ `ROUND_CONV = 1` por default (2026-11-15); quedan los pendientes chicos del núcleo.
2. **D: software del PS y modelos C++ del resto de la cadena** (mediano, sin placa): infraestructura del PS, U en C++, MAC y CORDIC en C++. Con esto toda la cadena queda modelada bit a bit.
3. **Datos reales: fastMRI** (mediano, sin placa, en paralelo con 2): revisa máscaras, ancho de entrada, λ y mapas.
4. **Decisiones de arquitectura del sistema** (necesita la placa): medir el ancho de banda agregado y con eso decidir *corner-turn*, carriles (P = 4 FFT y M = 4 MAC para 21 ms por trama) y cómo traer U''.
5. **RTL de lo que falta** (lo más grande): `fft2d` con memoria, MAC con 4 carriles, CORDIC, wrappers AXI-Stream y DMA.
6. **Integración en placa** (grande): v1 con el núcleo, después la `fft2d`, después la cadena completa; medir fps y calidad. Cierra con la **demostración como video** (Integración PS–PL); el formato de la presentación se acuerda en ese momento.
7. **Escribir la tesis**.
8. **Variante para después de cerrar 1024 × 1024 (pedido de Julián, 2026-12-05): imágenes más chicas y más aceleración, sin DDR para lo intermedio.** La DDR quedaría solo como fuente de datos precargados (tramas y U''). Primeras cuentas (memoria en chip del XCK26: 64 URAM = 2,25 MiB y 144 RAMB36 = 0,63 MiB; verificadas en Python):

   | N, Af | Imágenes plegadas de las 8 bobinas | Acumuladores P de toda la imagen (bobina por bobina) | Corner-turn de una bobina | U'' por trama (desde la DDR) |
   |---|---|---|---|---|
   | 1024, 2 (el diseño actual) | 16 MiB | 9 MiB | 2 MiB | 32 MiB |
   | 512, 2 | 4 MiB | 2,25 MiB | 0,5 MiB | 8 MiB |
   | 512, 4 | 2 MiB | 2,25 MiB | 0,25 MiB | 8 MiB |
   | 256, 2 | 1 MiB | 0,56 MiB | 0,125 MiB | 2 MiB |
   | 256, 4 | 0,5 MiB | 0,56 MiB | 0,06 MiB | 2 MiB |

   Con 256 × 256 entra todo en chip con cualquier Af; con 512 × 512 y Af = 4, las imágenes plegadas o los acumuladores ocupan casi todas las URAM y el corner-turn tendría que ir a BRAM. Con Af = 4 sube el factor g (más ruido): hay que medirlo con fastMRI (los datos ya lo permiten). ⏳ Se estudia una vez cerrado 1024 × 1024.

El **camino largo** es 4 → 5 → 6. Los pasos 2 y 3 se pueden hacer sin la placa y alimentan las decisiones de 4.

## Riesgos y preguntas abiertas

Movido del §10 de la bitácora (2026-11-15); las notas en cursiva son el estado actual.

- **El unfolding sin RTL** es la mitad del presupuesto de tiempo.
- **Los coeficientes de unfolding (32 MiB por trama)** pueden ser el mayor consumidor de ancho de banda.
- **El ancho de entrada** depende de un dato que todavía no tenemos (el SNR de fastMRI). *Resuelto con datos (2026-12-05, H38): con 394 cortes de fastMRI el ruido térmico queda en ≥ 3,4 LSB de 16 bits; 16 bits alcanzan (pérdida ≤ 0,03 dB). Falta la confirmación de Julián.*
- **El sesgo del redondeo** en 16 bits: ¿cuánto pesa en la imagen final? *Resuelto con el redondeo convergente (§4.6): desaparece, y con 16 bits el error rms baja de ~1,0 a ~0,66 LSB.*
- **U'' llena un puerto HP** (2026-11-18). *Resuelto con F1 (2026-12-06): con un carril de `unfold` U'' se lee a 1,6 GB/s, medio puerto HP de 128 b a 200 MHz.* Lo de antes: con M = 4 se lee a 3,2 GB/s, que es exactamente el teórico de un puerto HP de 128 b a 200 MHz (en el bring-up se midió el 99 % del teórico a 100 MHz). Va solo por un puerto (HP1 en el diagrama de arquitectura) y queda al límite; si no alcanza: U'' de menos bits, o repartirla en dos puertos. Se ve en la medición 4b.
- **El ancho de banda real de DDR4 para la PL**: el pico teórico según DS987 es 19,2 GB/s (el 17,07 de antes parece ser DDR4-2133). Falta medir el agregado con varios puertos HP (§7); la fase de FFT con P = 4 necesita ~6,4 GB/s. *H30 (2026-11-16, 🟡): nuestros diseños dejan la DDR, muy probablemente, a 2133 MT/s, así que el pico es 17,07 GB/s (37 % con P = 4, en vez de 33 %).*
- **Software del PS: bare-metal, PetaLinux o PYNQ** (2026-11-18). Hoy todo el código del PS es bare-metal (bring-up y `ps_sense`, que también compila para Linux en el A53: `make compile-a53-linux`). Julián espera que el asesor sugiera PetaLinux o PYNQ. La PL no cambia (AXI DMA + AXI-Lite); cambia cómo se mueven los buffers (memoria contigua y caché) y cómo se controla. Con PYNQ se podría comparar en la placa contra la referencia en Python directamente. A decidir después de la reunión (todavía no fue; Julián solo va a llevar la pregunta de los 20 fps).
- **Cómo llegan los datos de entrada a la DDR** (2026-12-05, H35): a 20 fps son 2,68 Gb/s y el KV260 tiene un solo Ethernet de 1 Gb/s. **Decidido (Julián, 2026-12-05): precargar N tramas en la DDR** (microSD o JTAG) y medir el *throughput* desde ahí ([07 §6](07_integracion.md)). **La demostración tiene que ser visual, como un video:** el KV260 tiene DisplayPort 1.2a y HDMI 1.4 (DS986 v1.1; en su diagrama de bloques salen de un *video splitter*, probablemente del controlador DisplayPort del PS, ⏳ confirmarlo con UG1089 y el esquemático), así que la PL escribe cada imagen en un *framebuffer* de la DDR y el monitor la muestra a 20 fps; por ejemplo, recorriendo los 16 cortes de un estudio (16 U'') de ida y vuelta. Falta: el formato del *framebuffer* (de u16 a 8 bits de gris, con ventana y nivel) y quién lo convierte (PS o un bloque chico en la PL). ⏳ Falta cerrar el formato de entrada y qué calcula cada lado (mapas, g_l, λ, D: [datasets_reales §9.2](datasets_reales.md)).
- **Qué significa "20 fps a 1024 × 1024"** (2026-11-16; cuentas y antecedentes del 2026-11-18 abajo). Weiger 2000 hace SENSE en tiempo real con 128 × 96 y 13–35 ms por imagen, y ningún escáner cartesiano adquiere 512 líneas de phase-encode cada 50 ms. Conviene presentarlo como **throughput de reconstrucción** (cuántas imágenes por segundo puede reconstruir el sistema), no como adquisición en tiempo real. Las matrices *multicoil* de fastMRI son más chicas que 1024 × 1024 (⏳ verificar con los datos).
  - *Cuentas (2026-11-18, verificadas en Python):* 512 líneas en 50 ms son 97,7 µs por línea. Leer 1024 muestras en ~78 µs pide un ancho de banda de recepción de ~13 MHz (el SNR cae ×7,2 contra 250 kHz) y un gradiente de lectura de ~1,2 T/m con FOV de 25 cm (~1,0 T/m con 31 cm), contra unos 40–80 mT/m de un equipo clínico (valor típico, de memoria). Con un FLASH cartesiano normal (1024 muestras a 250 kHz = 4,1 ms de lectura, TR ≈ 5 ms) la imagen tarda 512 × 5 ms = 2,6 s. Un EPI de un disparo no llega: el tren de ecos está limitado por T2* (decenas de ms). Weiger 2000 (tabla 1, verificada en el PDF): 128 × 96, 21 líneas adquiridas por imagen (SENSE R = 2,67 + medio Fourier), EPI segmentado de 3 × 7 ecos, 34,5 ms por imagen; nosotros pedimos 24 veces más líneas con 8 veces más muestras cada una.
  - *Antecedentes (2026-11-18, solo resúmenes; ver [bibliografía](bibliografia.md)):* el tiempo real existe a resoluciones de ~1,5–2,5 mm con trucos de adquisición (EPI, radial muy submuestreado: Uecker 2010, 20 ms por imagen) y la reconstrucción es el cuello de botella (GPU: Gadgetron; FPGA: Siddiqui 2017, Inam 2020 en una ZCU102). Propuesta para la tesis: 20 fps a 1024 × 1024 = 21 Mpíxel/s de *throughput* de reconstrucción, unas 11 veces lo que pide un tiempo real típico de 192 × 192 a 50 fps (1,8 Mpíxel/s). Discutirlo con el asesor.
