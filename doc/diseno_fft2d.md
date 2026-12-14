# Diseño del RTL de la FFT 2D (borrador)

*Borrador para la bitácora (iría como `doc/diseno_fft2d.md`, en el estilo de [diseno_unfold_cordic.md](diseno_unfold_cordic.md)). Escrito por un agente el 2026-11-29 en la PC con Ubuntu, retomando el trabajo del agente de la PC con WSL2 (scripts s1–s5, 2026-11-20). **Nada de esto está confirmado por Julián**: cada decisión F tiene opciones, una recomendación y por qué; las preguntas abiertas están al final.*

*Scripts (en `/home/jfont/mri-fpga-wip/fft2d_teoria/scripts/`, cada uno con su `*.salida.txt`; todos terminan en `== OK`): `s1_flujo.py` (tiempos), `s2_direcciones.py` (generador, contra el modelo C++ `fft2d`), `s3_fftshift.py` (convenciones), `s4_reorden.py` (coil reorder, U'', imagen), `s5_presupuesto.py` (cuentas), `s6_corner_turn.py` (pipeline del módulo `corner_turn`, nuevo; en el parche va como `model/corner_turn_theory.py`, con el cruce contra los vectores del C++, que acá es `s7_cruce_cpp.py`). Se corren con `python3 sN.py --repo <clon>` (s1, s5 y s6 no necesitan el repo). Copia en `entrega/scripts/`.*

---

## 0. Resumen

| # | Decisión | Recomendación | Estado de la verificación |
|---|---|---|---|
| F1 | Paralelismo | **Un carril por bloque** (un núcleo por pasada, un `unfold`, un CORDIC) y **fases solapadas**: la FFT de la trama n + 1 mientras `unfold` despliega la n. ✅ **Decidido por Julián (2026-12-06)**, con (b) en serie como primer paso del bring-up; la latencia (~45 ms) no es requisito | s1: 8T = 20,97 ms por trama en régimen (47,7 tramas/s), 3 buffers de A_l; cuentas rehechas por Claude |
| F2 | Memoria del corner-turn | **In situ en las 64 URAM288**, una bobina entera, **2 muestras por palabra** (64 de 72 bits), escritura de media palabra con BWE | s2, s5, s6; RTL `corner_turn` en sim (vm 19/19, tamaño completo con 3 bobinas) |
| F3 | Arranque del lector | **Disparo en la muestra K0 = 0 de la última fila** de la bobina | s1, s6: RAW ≥ 512, WAR = 1023; acepta cualquier hueco entre filas |
| F4 | Generador de direcciones | **A (rotación de 19 bits, período 19)**, hecho como tabla: contador de fase + mux de 19 entradas por bit. ✅ **Decidido por Julián (2026-12-06)**: implementado a 200 MHz dentro de `a_rd8_casc16` (301 LUT el módulo entero; el camino crítico no es el generador) | s2, s6, gtest y vm del RTL (también B y B + fftshift); implementación |
| F5 | Orden, fftshift, fastMRI | **Nada en el datapath**: bit-reverso de los dos ejes y fftshift absorbidos en U'' y en las direcciones de escritura de la imagen; mapas en la grilla del hardware. ✅ **Decidido por Julián (2026-12-06)**: la PC hace S_hw = ifftshift(S) (mapas en la PC, opción A); el escritor usa X = x ⊕ 512, Y = p + 512·(1 − a); con líneas pares no hace falta el (−1)^a en U | s3, s4; identidad y direcciones rehechas por Claude en NumPy (N = 64 y 1024, error 4·10⁻¹⁵; reconstrucción exacta) |
| F6 | Primitiva y latencia de lectura | **Memoria inferida** (`ram_style = "ultra"`, escrita como la plantilla de `xpm_memory` de 2024.2), **RD_LAT = 8**, **`cascade_height = 16`** (decidido por Julián el 2026-12-06 con la implementación: WNS +1,587 ns, 301 LUT, 393 FF; con 0 no se arma la cascada, H40) | sim, vm, síntesis e implementación ([05 §5.9](05_verificacion.md)) |
| F7 | Salida hacia `unfold` | A_l a la DDR por bobina (coil-major); **coil reorder** por bloques de B = 1024 posiciones (8 trozos de 4 KiB, BRAM ping-pong de 64 KiB); U'' en `pos_coil_a`; imagen por columnas de 2 KiB. ✅ **Decidido por Julián (2026-12-06)**: B es un parámetro (1024 por default, 2048 si la 4b lo pide); la imagen `[RO][PE]` es la orientación de fastMRI (no hay que transponer) | s4; orientación verificada contra `reconstruction_rss` |
| F8 | Presupuesto | HP0 1,6 GB/s (lecturas), HP1 1,6 (U''), HP3 0,9 (escrituras): 4,1 GB/s = 24 % de 17,07; 132 MiB de DDR; ~34 RAMB36; 64 URAM (100 %); 40 DSP | s5 (cuentas) |
| F9 | `sense_ctrl` | secuencia por trama con 3 buffers de A_l; reset síncrono de la `fft2d` (núcleos + corner-turn); errores pegajosos | diseño, sin código |
| F10 | Si no entra o no cierra | RD_LAT mayor → bancos por región de reloj (`cascade_height = 16`) → primitivas a mano → corner-turn en DDR por bloques | números en s5 |

**Números clave:** una bobina = T = 1024 × 512 = 524 288 muestras = 2,621 ms a 200 MHz; una trama (8 bobinas) = 8T = 4 194 304 ciclos = **20,97 ms** en régimen (la primera trama, 9T + 549 = 23,59 ms); `unfold` de un carril, también 8T. Solapadas, **una trama cada 20,97 ms (47,7 tramas/s)**; con `unfold` un 10 % más lento por la DDR, 23,07 ms (43,3 tramas/s). Sin solapar, 44,6 ms (22,4 tramas/s). La latencia de una trama (k-space completo → imagen) es ~44,6 ms en los dos casos: el solapamiento mejora el throughput, no la latencia.

---

## 1. Flujo de una bobina y de una trama

```
DDR ─HP0─► MM2S ─► FIFO de 2 filas ─► núcleo 1 (N1 = 1024, IFFT) ─► corner_turn (64 URAM) ─► núcleo 2 (N2 = 512 + etapa final) ─► FIFO ─► S2MM ─HP3─► DDR (A_l)
 k-space                (H23: filas         L1 = 1040            disparo en la última fila        L2 = 527                 (sin backpressure)
 16 MiB/trama            contiguas)                               LATENCY = RD_LAT + 2
```

**Una bobina.** La pasada 1 saca la fila r de la bobina j en N1 ciclos seguidos (el núcleo exige filas contiguas, H23); entre filas puede haber huecos. El corner-turn escribe cada muestra en el ciclo en que llega (t = r·N1 + slot). Cuando llega la muestra K0 de la **última** fila, el lector arranca y lee T posiciones seguidas, una por ciclo, sin huecos (la pasada 2 necesita cada columna de 512 contigua): eso es la entrada del núcleo 2.

**Primera salida** (entrada continua desde el ciclo 0, RD_LAT = 8). *Corregido el 2026-12-06 con el modelo ciclo a ciclo (§9, paso 3):* con la convención de la FFT un registro solo tiene latencia 0 y **cada conexión entre módulos suma 1**. El "+ 2" de abajo eran las 2 conexiones directas (núcleo 1 → `corner_turn` → núcleo 2), no registros. El modelo pone además un registro en cada frontera (decisión del 2026-12-06), que agrega 2 conexiones más:

```
L1 + (N2 − 1)·N1 + K0 + (RD_LAT + 2) + 4 + L2  =  1040 + 523 264 + 0 + 10 + 4 + 527  =  524 845 ciclos  =  2,624 ms   (modelo, verificado)
L1 + (N2 − 1)·N1 + K0 + (RD_LAT + 2) + 2 + L2  =  524 843                                                              (sin registros de frontera)
```

contra 525 857 del modelo de hoy con ping-pong ideal (L1 + T + 2 + L2): el in situ empieza a leer 1023 ciclos antes porque no espera a que la bobina esté entera. ✅ Confirmado por el modelo ciclo a ciclo con el `corner_turn` (2026-12-06, [05 §5.7](05_verificacion.md)): primer `o_valid` en 524 845 a tamaño completo. s1 da 524 837 con su modelo de tiempos (DW = 1, RL = 4): la diferencia son los registros supuestos.

**Régimen.** La pasada 1 escribe la bobina j + 1 mientras la pasada 2 lee la j, cada una a una muestra por ciclo: una bobina cada T ciclos, **una trama cada 8T = 20,97 ms**, sin pausa entre bobinas ni entre tramas (el corner-turn no distingue tramas: la bobina 0 de la trama n + 1 sigue a la 7 de la n, y la fase del generador sigue contando). s1 §1: lector sin huecos entre bobinas, RAW mínimo 512, WAR mínimo 1023.

**Huecos y pausas.** Si el k-space llega con huecos entre filas, o con una pausa entre tramas, el lector arranca más tarde (el disparo es una muestra, no un ciclo): aparecen huecos entre bobinas a la salida, que el núcleo 2 acepta (H23). s1 §3: huecos al azar de 0–64 ciclos entre filas y 1 ms entre tramas, 24 bobinas, sin violaciones.

**Parada.** Alcanza con no mandar más k-space: el lector de la última bobina ya se disparó con su última fila y la vacía solo; el núcleo 2 también se vacía solo (`core_timing.cpp`, chequeado con el modelo C++: la última trama sale sin que entre otra). No hace falta flush.

**Trama 0 (arranque):** de la primera entrada a la última salida, 9T + 549 ciclos = 23,59 ms (s1). Las siguientes, cada 8T.

### F1. Paralelismo y solapamiento

| Opción | FFT por trama | `unfold` | Trama | Contra |
|---|---|---|---|---|
| **(a) un carril, fases solapadas** ✅ | 8T = 20,97 ms | 8T = 20,97 ms (1 carril, 2 MAC/ciclo) | **20,97 ms** (máx. de las dos); 23,07 con `unfold` ×1,1 | 3 buffers de A_l en la DDR (48 MiB); `sense_ctrl` maneja dos tramas a la vez |
| (b) un carril, en serie | 9T = 23,6 ms | 8T | 44,6 ms (22,4 fps) | sin margen para nada más (20 fps = 50 ms) |
| (c) P = 4 / M = 4 de [02](02_arquitectura.md) | 11,8 ms (2 núcleos por pasada) | 10,5 ms (2 carriles) | ~22 ms en serie | corner-turn de dos carriles (bancos por paridad, H33); U'' a 3,2 GB/s = un puerto HP entero |

**Recomendación: (a).** Da lo mismo que (c) en throughput con la mitad del hardware y con U'' a 1,6 GB/s (medio puerto HP); el corner-turn es el más simple (un banco, un carril). Con 2 buffers de A_l el período sube a 22,0 ms (la entrada de la trama f espera el fin del `unfold` de la f − 2); con 3 no espera (s1 §6). (c) queda como camino si alguna vez hace falta bajar la latencia.

---

## 2. Orden de las muestras y fftshift

### F5. Qué se absorbe y dónde

El núcleo saca cada pasada en **bit-reverso** y calcula la IDFT pura (sin shifts, §3.8 de [03](03_fft_r22sdf.md)). Con el generador A, la muestra o = t1·N2 + t2 de la salida de la `fft2d` es A[p = br9(t2), x = br10(t1)] (la misma convención que el modelo C++ de hoy y que el buffer de U'' de `ps_sense`).

**Convención de fastMRI (s3, verificado):** fastMRI guarda `K = fftshift(fft2(ifftshift(img)))` (k-space centrado **y** imagen centrada). El hardware, sin shifts, entrega

```
y_hw[x, p]  =  (−1)^(x + p) · fold( ifftshift(c) )[x, p]
```

o sea **los cuadrantes cambiados**, no solo un signo. Lo que dice [datasets_reales.md](datasets_reales.md) §3.8 ("con k-space centrado |m̂| no cambia") vale para `fftshift(fft2(c))` (el check D de `fft2d_ref`), no para la convención de fastMRI: hay que corregirlo en la bitácora. El signo (−1)^(x + p) es común a las 8 bobinas y a las dos réplicas (p y p + 512 tienen la misma paridad) y desaparece con la magnitud.

**Arreglo sin hardware:**
1. Los mapas tienen que estar en la grilla del hardware: S_hw = ifftshift(S). Si el PS estima los mapas de las líneas ACS con la misma IDFT sin shifts que usa el hardware, ya salen en esa grilla y no hay que hacer nada. ✅ *Verificado el 2026-12-13 con 4 cortes de fastMRI ([teoria_sense §6.4–6.5](teoria_sense.md), H42): salen $(-1)^{x+y}$ ifftshift(S), con diferencia 0,0, y la imagen en magnitud es la misma.*
2. La imagen se escribe con direcciones: x = br10(t1) XOR 512 e y = br9(t2) + 512·(1 − a) (s3 3b: error 1,3·10⁻¹⁵).
3. Si el submuestreo toma las líneas impares (δ = 1), las réplicas se suman con (−1)^a: va en U (S_eff[l, a] = (−1)^a S[l, a]; s3 §4).

**Recomendación:** nada en el datapath; (1) en el PS, (2) en el escritor de la imagen (cables y un XOR), (3) en U. Con el generador B + fftshift (F4) la columna x ya sale en orden natural y desplazada, pero el escritor de la imagen igual tiene que reordenar y (bit-reverso de la pasada 2 y la réplica), así que B no ahorra nada acá.

---

## 3. El corner-turn

### F2. Memoria: in situ en URAM con dos muestras por palabra

**Capacidad (DS987 v1.6, tabla 5; UG573 v1.14 cap. 2):** 64 URAM288 × 4096 palabras × 64 bits útiles = 2^24 bits = **una bobina exacta** (2^19 muestras de 16 + 16 bits). Con una muestra por palabra entra media bobina; un ping-pong de dos bobinas (4 MiB) no entra ni sumando las 144 RAMB36 (2,25 + 0,63 MiB). Por eso **in situ**: la bobina j + 1 se escribe en las direcciones de las que se va leyendo la j.

**Ubicación (consulta de sitios con Vivado 2024.2, `link_design` sin sintetizar, 2026-11-29; repite la del agente anterior):** las 64 URAM288 están **en una sola columna** (X0), 16 por región de reloj: X2Y0 (URAM288_X0Y0–Y15) a X2Y3 (Y48–Y63). Las 144 RAMB36 están en 3 columnas de 48; las regiones X2Y0–X2Y3 (las de la URAM) tienen 24 RAMB36 cada una. Salida: `sites/sites.salida.txt`.

**Media palabra.** La palabra de 72 bits lleva dos muestras: dirección física de 19 bits, palabra = fís >> 1 (18 bits, 2^18 palabras), mitad = fís & 1. Se escribe una muestra por ciclo, o sea **media palabra con byte write enable**: en modo PARITY_INTERLEAVED cada bit de BWE habilita 8 bits de datos y uno de paridad (UG573 v1.14 cap. 2, tabla 36: BWE[k] → DIN[64 + k, 8k + 7 : 8k]), así que la mitad baja son BWE[3:0] (DIN[31:0]) y la alta BWE[7:4]. Con muestras de 18 + 18 bits también entra: la mitad baja serían DIN[31:0] + DIN[67:64] (36 bits) — el RTL de prueba acepta NB = 18 con columnas de 9 bits y lo simulé así (`nb18_16x8`). Se lee la palabra entera y un mux elige la mitad. **Sin BWE no anda**: escribir la palabra entera pisa la otra mitad, que todavía no se leyó (s2 §2: 262 144 medias palabras pisadas por bobina con el adelanto 1; mutante "sin BWE" detectado en el vm).

**Lectura y escritura en el mismo ciclo** (UG573 v1.14 cap. 2: "each port can independently perform either one read or one write operation per clock cycle"; "Dual port operation is achieved by executing port A operation followed by port B operation in a single cycle"; "Address collision is not possible with UltraRAM"). Cada ciclo hay una lectura (lector) y una escritura (escritor). Con K0 = 0 (F3) **nunca coinciden en la dirección**: el lector va 1023 ciclos adelante. Solo con K0 = N1 − 1 el escritor de la bobina j + 1 usa la misma dirección en el mismo flanco que el lector de la j, y ahí vale que la lectura dé el dato viejo (read-first). El RTL está escrito read-first igual (lo pide la plantilla de XPM para URAM, F6) y el caso `a_16x8_k0max` / `full_a_k0max` lo ejercita (mutante "write-first" detectado solo ahí).

**Recomendación: in situ en URAM.** Cero tráfico extra en la DDR, que es el recurso más ajustado. Contras: usa el 100 % de la URAM y no escala (una bobina más grande no entra).

### F3. Arranque del lector y protocolo

| Opción | Qué pasa |
|---|---|
| bandera "lleno" como el modelo de hoy | no sirve in situ: cuando la bobina j está entera, la j + 1 ya tendría que estar escribiéndose donde se lee la j |
| disparo en la penúltima fila | sin huecos anda (RAW = k − 512), pero un hueco entre las dos últimas filas hace que el lector alcance al escritor (s1 §4: con 600 ciclos, RAW = −112) |
| **disparo en la muestra K0 de la última fila** ✅ | la fila que falta llega contigua (la saca el núcleo de un tirón), así que ningún hueco de la entrada la afecta |

**Márgenes con el pipeline del RTL** (s6 §2, fórmulas comparadas con el cálculo por flancos; un registro de dirección en cada puerto):

```
RAW (se lee algo ya escrito), slot c de la última fila:   c·(N2 − 1) + N2 + K0   ≥ N2 + K0  =  512 con K0 = 0
WAR (no se pisa algo sin leer):                            N1 − 1 − K0            =  1023 con K0 = 0
```

Ventana válida del arranque con entrada continua: N1 + N2 − 2 = 1534 ciclos (s1 §5). **Recomendación: K0 = 0** (máximo margen de WAR, arranque más temprano, misma dirección nunca en el mismo ciclo). El lector nunca está ocupado cuando llega un disparo: el disparo de la bobina j llega al menos T ciclos después del de la j − 1 y el lector tarda exactamente T (s6 §3: sin burbujas entre bobinas con la entrada continua).

**Contrato de entrada:** filas contiguas (lo cumple el núcleo de la pasada 1). Si la última fila llegara con un hueco mayor que el margen, el lector leería un dato viejo: el RTL lo detecta exacto (`o_err` cuando Q(s) ≥ contador del escritor y el lector está en la bobina que todavía se escribe; s6 §3 y gtest: `o_err` en exactamente los ciclos con lectura vieja).

### F4. Generador de direcciones

La bobina j se escribe en W_j(t) y se lee en W_{j+1}(s) = W_j(Q(s)), con W_0 = identidad, así que W_j = Q^j. Q es una permutación de los 19 bits del índice (más un XOR en B + fftshift): bit i de W_j(s) = s[SRC(j, i)] ⊕ X(j, i).

| | Q | Período (1024 × 512) | Orden de salida | Qué cambia aguas abajo |
|---|---|---|---|---|
| **A** ✅ | s = c·N2 + k → t = k·N1 + c (rotación de 10 bits) | **19** (19 / mcd(10, 19)) | x = br10(t1), p = br9(t2): el de hoy | nada: es el orden del modelo C++ `fft2d`, de `ps_sense` (U''), de `unfold_ref.py` y de `fft2d_check_full.py` |
| B | s = x·N2 + k → t = k·N1 + br10(x) | **4** | x natural | U'' y la referencia cambian de orden (`pack_hw`, `ps_sense`, el modelo de la `fft2d`) |
| B + fftshift | t = k·N1 + br10(x ⊕ 512) | **8** | x natural y desplazada | ídem, y además el fftshift de x |

**Hardware (lo que está en `corner_turn.v`):** un contador de fase por puerto (escritor y lector; el lector toma la fase del escritor + 1 al dispararse) y, por cada bit de dirección, un mux de PERIOD entradas cuyas entradas son bits del contador (más el XOR, constante por fase). Las tablas SRC y X son constantes de elaboración. Para A: 19 muxes de 19:1 por puerto (~4–5 LUT6 por bit, dos niveles; unos 100–200 LUT entre los dos puertos, estimado sin sintetizar); para B: muxes de 4:1 (una LUT6 por bit). El RTL de prueba tiene los tres modos (`ADDR_MODE`) y verifiqué los tres en gtest y vm.

**Media palabra:** el bit 0 de la dirección física es la mitad; con A va pasando por todos los bits del contador a lo largo de las 19 fases. No importa cuál bit sea la mitad (es un cambio de nombres de la memoria): con la mitad en el bit alto **en los dos puertos** el vm da igual (mutante equivalente, a propósito); en un solo puerto (el escritor o el lector) falla. *Nota:* en la primera corrida de mutaciones este mutante "equivalente" salió detectado; era un error del mutante, que cambiaba solo el registro de dirección del escritor (`r_wa`, `r_wh`) y no el del lector. Corregido para que cambie los dos, no se detecta, como tiene que ser; el viejo quedó como un mutante más ("solo el escritor"), detectado.

**Restricción nueva de B (s6 §2, verificada en el RTL y en el C++):** el peor caso es x = 1, que lee el slot br(1) = N1/2 de la última fila. El margen es 2·N2 + K0 − N1/2, así que **con N1 ≥ 4·N2 la opción B necesita K0 > 0** (y B + fftshift, uno más). En 1024 × 512 no pasa (margen 512, o 511 con el fftshift). A anda siempre con K0 = 0. Las dos guardas (doble `$fatal` y `static_assert`) cortan esos casos.

**Recomendación: A.** La diferencia de costo es del orden de 100 LUT de 117 120 y los dos caminos son de dos niveles de LUT antes de un registro; A no toca nada de lo ya verificado (U'', `ps_sense`, el modelo de la `fft2d`). B queda si el camino del mux no cierra a 200 MHz (se ve en la síntesis: caso `b_rd8`) o si Julián prefiere x natural.

### F6. Primitiva, latencia de lectura y cascada

| Opción | Pros | Contras |
|---|---|---|
| **(a) memoria inferida** (`(* ram_style = "ultra" *)`) ✅ | simula con el flujo del repo (XSim sin librerías); escrita igual que la plantilla interna de `xpm_memory.sv` (2024.2: un `always` por columna de escritura, lectura registrada con el enable, RD_LAT − 1 registros con el enable atrasado), así que Vivado ve el mismo patrón que con XPM | depende de que Vivado infiera bien la BWE y la cascada de 64 |
| (b) `xpm_memory_sdpram` (MEMORY_PRIMITIVE "ultra") | la vía documentada por AMD | XSim necesita `-L xpm` (`run_xsim.tcl` no lo pasa); en SDP con URAM solo admite `WRITE_MODE_B` read_first o write_first, y write_first exige `READ_LATENCY_B ≥ 3` (DRC de `xpm_memory.sv` 2024.2, líneas 604–611) |
| (c) 64 URAM288 a mano | control total (CASCADE_ORDER, SELF_ADDR/SELF_MASK, REG_CAS; UG573 v1.14 cap. 2, atributo SELF_MASK: 11'h7C0 cuando hay de 31 a 64 URAM en cascada) | mucho código y fácil de equivocar; solo si (a) y (b) fallan |

**Lo que hay en `corner_turn.v`:** `MEM_IMPL` = 0 (a, default) o 1 (b). Verifiqué (b) a mano en XSim con `-L xpm`: 8 casos, incluidos dos de tamaño completo, idénticos a (a) ciclo a ciclo (`xpm_check/run_xpm.sh`).

**Latencia de lectura (RD_LAT, etapas desde la dirección registrada hasta el dato).** UG573 v1.14 cap. 2: "Cascade mode latency is a function of the size of the UltraRAM chain, frequency target, and other constraints"; "Cascading from one clock region to the next clock region above can require additional pipeline registers on both the input and output side of the cascade chain" (y la figura 38, "insert the optional pipeline registers on both sides when crossing a clock region boundary"). La cadena de 64 cruza 3 fronteras de región. Mi estimación (no verificada: UG901, que explica cómo Vivado reparte los registros, no está en esta PC): 1 (lectura) + OREG + 2 por frontera ≈ 8. **Default RD_LAT = 8**; la latencia no importa en el sistema (8 ciclos = 40 ns contra 2,6 ms por bobina). La síntesis de prueba barre 4 y 8; si 8 no cierra, probar 12–16 (el parámetro llega hasta 16).

**Cascada en bancos (`CASCADE_HEIGHT` = 16):** atributo `cascade_height` de la memoria inferida (y parámetro del XPM): cuatro cadenas de 16, una por región de reloj, y un mux 4:1 de 64 bits a la salida (unos 64 LUT + 64 FF, estimado). Es el plan B si la cascada entera no cierra. Caso de síntesis `a_rd8_casc16`.

---

## 4. Salida hacia `unfold`

### F7. A_l a la DDR, coil reorder, U'' y la imagen

`unfold` necesita las 8 bobinas de cada posición seguidas (P2, decisión 13 de D2), y la FFT las saca de a una bobina por vez: entre medio hay que guardar 7 bobinas (14 MiB). No entra en el chip (la URAM ya está llena con el corner-turn): **A_l va a la DDR** (16 MiB por trama).

| Paso | Recomendación | Números (s4, s5) |
|---|---|---|
| Escritura de A_l | **coil-major** ([l][o], 2 MiB seguidos por bobina): un S2MM secuencial, ráfagas largas | 0,8 GB/s en HP3 |
| Lectura para `unfold` | **coil reorder** por bloques de B = 1024 posiciones: 8 trozos de 4 KiB (uno por bobina, separados 2 MiB) a una BRAM ping-pong, y de ahí el stream (o, l) con l adentro e `i_last` con l = 7 | BRAM 2 × 8 × 1024 × 32 b = 64 KiB = **16 RAMB36**; 0,8 GB/s en HP0 |
| U'' | orden **`pos_coil_a`** ([o][l][a]): 2 palabras de 32 b por ciclo, en secuencia, en el mismo orden que el stream | 1,6 GB/s en HP1; P del MAC igual al producto directo (s4 §3) |
| Imagen | por columna t1: 1024 píxeles u16 a una BRAM con y = br9(t2) + 512·a (con fftshift: 512·(1 − a)) y la columna entera a la DDR en x = br10(t1) (con fftshift: ⊕ 512): **imagen x-major** (transpuesta) | ráfagas de 2 KiB; BRAM 2 × 2 KiB = 1 RAMB36; 0,1 GB/s |

Alternativa para A_l: la `fft2d` escribe "por bloques" ([b][l][B], trozos de 4 KiB cada 32 KiB) y `unfold` lee 32 KiB seguidos. Mueve el problema de las ráfagas cortas de la lectura a la escritura; no gana nada.

**Eficiencia de la DDR con trozos de 4 KiB (H21, H22, H30, [07](07_integracion.md)):** N½ ≈ 3 KiB se midió con un DMA disparado por software (con T_fijo ≈ 4,5 µs por transferencia); un motor en hardware que encadena comandos (DataMover, o el AXI DMA con SG) no paga eso en cada trozo. ⚠ La eficiencia real con 8 flujos de 4 KiB intercalados no está medida: es lo que tiene que contestar el paso 4b. Si no alcanza, B = 2048 (trozos de 8 KiB, 32 RAMB36).

**Imagen x-major:** la DDR queda con m^T; el PS (o el visor) la lee transpuesta. Escribirla y-major pediría escrituras de 2 bytes con stride de 2 KiB (un millón de transacciones por trama): no. ⏳ A confirmar con Julián.

*2026-12-06 (Claude, decidido con Julián):* "transpuesta" es solo respecto del k-space (`[PE][RO]` en la DDR). La imagen queda `[RO][PE]` (RO en las filas), que es **la orientación de fastMRI**: la RSS de fastMRI calculada como `[RO][PE]` coincide con `reconstruction_rss` con correlación 1,0000 (T2 `AXT2_200_2000544` y FLAIR `AXFLAIR_200_6002471`, corte 7; la transpuesta da 0,40 y 0,76). Se lee tal cual. Para mostrarla: los píxeles de la grilla de 1024 no son cuadrados (RO 440 mm / 1024 = 0,43 mm; PE ~220 mm / 1024 = 0,22 mm, con el sobremuestreo mantenido), y el objeto ocupa la mitad central del RO: la conversión a 8 bits de la demo recorta esas 512 filas y las duplica.

---

## 5. Presupuesto

### F8. Tráfico, memoria y recursos (s5; tasas pico de cada stream con las fases solapadas)

| Puerto (UG1085: tres caminos independientes al DDRC) | Qué | Tasa | Uso del puerto (128 b × 200 MHz = 3,2 GB/s por sentido) |
|---|---|---|---|
| HP0 (Port3), lecturas | k-space (0,8) + A_l para `unfold` (0,8) | 1,6 GB/s | 50 % |
| HP1 (Port4), lecturas | U'' | 1,6 GB/s | 50 % |
| HP3 (Port5), escrituras | A_l (0,8) + imagen (0,1) | 0,9 GB/s | 28 % |
| **Total DDR** | | **4,1 GB/s** | **24 % de 17,07 GB/s** (2133 MT/s, H30); 21 % de 19,2 |

Por trama: 16 (k-space) + 16 + 16 (A_l, ida y vuelta) + 32 (U'') + 2 (imagen) = 82 MiB; a 20 fps, 1,72 GB/s promedio.

| Recurso | Uso | De | Nota |
|---|---|---|---|
| DDR | 132 MiB | 4096 MiB | k-space en anillo de 3 tramas (48), A_l × 3 (48), U'' (32), imagen × 2 (4) |
| URAM288 | **64 (100 %)** | 64 | el corner-turn; no queda nada |
| RAMB36 | ~34 (24 %) | 144 | FIFO de entrada (2), FIFO de salida de la `fft2d` (4), coil reorder (16), FIFO de U'' (2), imagen (1 + 1), DMA/DataMover (~8, estimado sin verificar). Los núcleos FFT: 0 (líneas de retardo en LUTRAM, medido) |
| DSP48E2 | 40 (3,2 %) | 1248 | 2 núcleos × 16 + `unfold` 8 + CORDIC 0 |
| LUTRAM de los núcleos | ~61 Kb | 3,5 Mb | (1023 + 511) × 40 b |

---

## 6. Riesgos y alternativas

### F10. Si el corner-turn no entra o no cierra timing

En orden de costo (lo que tiene que mirar Julián en la síntesis está en la parte B del informe):

1. **No cierra 200 MHz con RD_LAT = 8:** subir RD_LAT (12, 16). No cuesta nada en el sistema.
2. **La cascada de 64 no cierra aunque haya registros:** `CASCADE_HEIGHT = 16` (4 bancos de 16, uno por región de reloj, mux 4:1 a la salida y decodificación de 2 bits para EN/BWE). Misma capacidad.
3. **Vivado no infiere URAM con BWE** (o la manda a BRAM/LUTRAM): `MEM_IMPL = 1` (XPM); si tampoco, URAM288 a mano.
4. **El generador no cierra** (improbable: dos niveles de LUT): opción B (mux 4:1) o registrar la fase un ciclo antes (el cambio de fase se conoce con anticipación).
5. **No entra en la URAM** (otra cosa necesita URAM, o muestras > 18 bits): corner-turn **en la DDR por bloques**: +1,6 GB/s en la fase FFT (0,8 escritura + 0,8 lectura) → 5,7 GB/s en total (33 % de 17,07); tiles de 32 × 128 o 64 × 64 muestras = 16 KiB por ráfaga (84 % de eficiencia con N½ = 3 KiB); buffers 2 × 32 filas + 2 × 128 columnas = 768 KiB = 24 URAM (las 192 RAMB36 que harían falta no existen: 144). Libera 40 URAM.
6. **`tile_transpose`** (tiles cuadrados en BRAM con ping-pong): ráfagas de una fila de tile, 256 B (TILE = 64) o 512 B (128): 8–14 % de eficiencia. **No sirve** para el corner-turn por DDR tal como está; habría que pasarlo a tiles rectangulares (es la opción 5).

Otros riesgos:
- **100 % de URAM** sin margen para otra cosa (por ejemplo, un caché de U''). Todo lo demás va en BRAM (34 de 144).
- **No escala:** con bobinas de 1024 × 1024 sin submuestrear (4 MiB) no entra; habría que ir a la opción 5.
- **Bobinas de 18 bits:** entra (72 bits = 2 × 36); simulado con NB = 18, no sintetizado.

---

## 7. `sense_ctrl` y la FFT 2D

### F9. Secuencia, reset y errores

**Interfaces de la `fft2d`** (propuesta): entrada AXI-Stream del MM2S (k-space) a través de una FIFO de 2 filas que solo suelta una fila cuando la tiene entera (H23); salida sin backpressure (como el núcleo) a una FIFO de 4096 muestras y de ahí al S2MM; `o_last` por bobina; `i_rst` síncrono; `o_err` del corner-turn.

**Secuencia por trama n** (3 buffers de A_l: n mod 3; 2 de imagen: n mod 2):
1. El PS (una vez por sesión) escribe por AXI-Lite: direcciones de los buffers, D de `unfold`, cantidad de tramas (o modo continuo); arranca.
2. `sense_ctrl` programa el MM2S del k-space de la trama n (16 MiB, una transferencia) y el S2MM de A_l[n mod 3] (16 MiB), y cuenta 8 `o_last` de la `fft2d`.
3. Con la trama n entera en A_l (y la trama n − 1 desplegada), arranca el coil reorder + U'' (MM2S de 32 MiB por HP1) + `unfold` + CORDIC + escritor de la imagen[n mod 2]. Mientras tanto, la `fft2d` ya está con la trama n + 1.
4. Regla para no pisar: la `fft2d` no arranca la trama f hasta que terminó el `unfold` de la f − 3 (con 3 buffers no espera nunca, s1 §6).
5. Imagen n escrita → interrupción al PS.

**Reset.** El núcleo FFT tiene `i_rst` síncrono; el `corner_turn` también (contadores, fases y valids; la memoria no hace falta borrarla). `unfold` y `cordic_mag` no tienen reset: el contador de bobinas se resincroniza con `i_last` (decisión 13 de D2) y sus valid arrancan en 0 al configurar la PL. Propuesta: `sense_ctrl` resetea la `fft2d` entera (los dos núcleos y el corner-turn juntos) al arrancar y después de un error, y espera a que se vacíen las FIFO y los DMA (los DMA tienen su propio reset, PG021). Con un aborto en medio de una trama, `unfold` puede sacar una posición mal antes de resincronizar (con `o_err`); decidido el 2026-12-06: `unfold` lleva `i_rst` (pregunta 7). **Implementado en la `fft2d` (2026-12-06, paso 4):** `i_rst` a los dos núcleos y al `corner_turn`, y borra los valid de las fronteras y el contador de `o_last`; después de un reset la `fft2d` arranca como recién configurada (el generador vuelve a la fase 0). Verificado con aborto a mitad de una bobina, justo después del disparo y con el generador en otra fase ([05 §5.7](05_verificacion.md)). UG573 v1.14 cap. 2 pide reset síncrono en los FF que manejan los pines de control de la URAM (ya es así).

**Errores (pegajosos en un registro de estado, con interrupción):** `o_err` del corner-turn (lectura vieja: la última fila llegó con huecos; no debería pasar nunca), `o_err` de `unfold` (posición mal cerrada), FIFO de entrada vacía en medio de una fila (no debería pasar si se suelta de a filas enteras), FIFO de salida llena (la DDR no acepta las escrituras de A_l a 0,8 GB/s: el núcleo no tiene backpressure y se perderían datos), errores de los DMA (registros de estado, PG021) y un watchdog de trama.

---

## 8. Preguntas para Julián

1. ~~**F1:** ¿un carril con fases solapadas (20,97 ms por trama, 3 buffers de A_l) en vez de P = 4 / M = 4? Si sí, hay que actualizar [02](02_arquitectura.md) y el diagrama.~~ **Sí (2026-12-06)**; 02 y el diagrama de estado, actualizados.
2. ~~**F2 / F6:** ¿se acepta usar el 100 % de la URAM para el corner-turn? (Depende de la síntesis de `corner_turn`.)~~ **Sí (2026-12-06)**: implementado a 200 MHz con cascada de 16.
3. ~~**F4:** ¿generador A (no cambia nada de lo verificado) o B (más barato, x natural, pero cambia U'' y los modelos)?~~ **A (2026-12-06).**
4. ~~**F5:** ¿los mapas se calculan en el PS con la misma IDFT sin shifts que el hardware? Corregir [datasets_reales.md](datasets_reales.md) §3.8 (la convención de fastMRI cambia los cuadrantes).~~ **Los calcula la PC y los pasa a la grilla del hardware con ifftshift (2026-12-06)**; §3.8 ya corregido (H36). ⏳ Verificarlo de punta a punta en la cadena con datos reales.
5. ~~**F7:** imagen x-major (transpuesta) en la DDR: ¿la lee así el PS / el visor?~~ **Sí: es la orientación de fastMRI (2026-12-06).**
6. ~~**F7:** ¿coil reorder con trozos de 4 KiB (B = 1024) o esperar a la medición 4b?~~ **B parámetro, 1024 por default; la 4b elige (2026-12-06).**
7. ~~**F9:** ¿`i_rst` en `unfold` y `cordic_mag`?~~ **En `unfold` sí, en `cordic_mag` no (2026-12-06).** `unfold` guarda el contador de bobinas `r_l` entre tramas: después de un aborto a mitad de una posición cierra mal 2 posiciones y prende `o_err` en una trama sana; el reset limpia `r_l` y los valid (~7 FF, sin tocar los registros de datos ni los DSP). `cordic_mag` es un pipeline puro con el valid como registro de desplazamiento: se vacía solo en 14 ciclos. Se hace junto con el RTL de la `fft2d`. La secuencia de `sense_ctrl` (anillo de 3 buffers, PS o PL) se decide al llegar a ese bloque.
8. ~~**RD_LAT:** ¿algún límite de latencia que no estoy viendo? (Para mí es libre.)~~ **RD_LAT = 8 (2026-12-06)**; la latencia de la cadena no es requisito.

## 9. Plan

1. **Julián: síntesis e implementación de `corner_turn`** (parte B): confirma F2 y F6 y elige RD_LAT, `CASCADE_HEIGHT` y la primitiva.
2. Explicar F1–F10 decisión por decisión y cerrar las preguntas.
3. ✅ **Modelo ciclo a ciclo de la `fft2d` con memoria** (2026-12-06, [05 §5.7](05_verificacion.md)): el ping-pong ideal de `fft2d.hpp` reemplazado por el `corner_turn` (in situ, disparo en la última fila) con un registro en cada frontera. Los 28 casos dan las mismas muestras bit a bit; solo cambia la latencia, a L1 + (N2 − 1)·N1 + K0 + RD_LAT + 6 + L2 (524 845) en vez de L1 + T + 2 + L2. `fft2d_check_full.py`: 0 diferencias. 3 casos nuevos para RD_LAT, K0 y el período del generador.
4. ✅ **RTL de la `fft2d`** (2026-12-06, [05 §5.7](05_verificacion.md); parche `fft2d_rtl_reset.patch`): dos `fft1d_r22sdf` + `corner_turn` + registros de frontera + `o_last` por bobina + `i_rst`, con la interfaz del modelo (la FIFO de entrada de 2 filas va en el wrapper AXI-Stream, decisión de Julián). vm 35/35 con todos los casos del modelo (incluida la ida y vuelta), 3 de reset y uno de tamaño completo (1 573 429 ciclos); el modelo del núcleo 1D tiene `i_rst` (vectores del 1D idénticos). ⏳ Que lo aplique Julián.
   - ✅ `i_rst` en `unfold` (F9, pregunta 7), 2026-12-06: parche `unfold_rst.patch` ([diseno_unfold_cordic](diseno_unfold_cordic.md) §5, paso 6); ⏳ que lo aplique Julián.
5. ✅ **Síntesis e implementación de la `fft2d`** (2026-12-13, [05 §5.7](05_verificacion.md)): 200 MHz con WNS **+0,362 ns** (Fmax 215,6 MHz), 64 URAM, 32 DSP, 0 BRAM, 5680 LUT, 2385 FF. Camino crítico: la BF2I escalada de la unidad 3 del núcleo 2 (384) → A del DSP, como en el núcleo solo. `unfold` con `i_rst`: +0,978 / +0,845 ns.
6. Después: coil reorder, escritor de la imagen, `sense_ctrl`, DMA (paso 6 / v1 en placa).

---

## 10. Qué está verificado y qué no

**Verificado en NumPy** (scripts s1–s6, todos `== OK`; s1–s5 los hizo el agente anterior y los volví a correr en esta PC con el clon de `453a7fe` (entre ese commit y `8e8b0eb` no cambió nada de `model/`): salidas idénticas, s3 con diferencias de 10⁻¹⁶):
- tiempos de una bobina, de una trama y del solapamiento con 2 y 3 buffers (s1);
- el generador A y B (y B + fftshift) a tamaño completo con medias palabras, la necesidad de BWE, y a 64 × 32 con datos reales del fantoma, ciclo a ciclo, **igual bit a bit al modelo C++ `fft2d`** (s2);
- las convenciones de shifts, incluida la de fastMRI, y las líneas impares (s3);
- el coil reorder, U'' en `pos_coil_a` y la escritura de la imagen (s4, solo movimiento de datos);
- las tablas del generador como Q^j, las fórmulas de margen contra el cálculo por flancos, la restricción de B con N1 ≥ 4 N2, y el pipeline del módulo `corner_turn` ciclo a ciclo en 86 casos chicos, con reset y con huecos que violan el contrato (s6).

**Verificado en C++ y XSim (parte B), con el parche aplicado sobre `8e8b0eb`:** el módulo `corner_turn` (modelo; gtest 19 casos / 171 tests; sim 19/19; vm 19/19, tres de tamaño completo, el más largo con 3 bobinas y 2,1 millones de ciclos; el pipeline de Python == el C++ ciclo a ciclo en 16 casos chicos; `MEM_IMPL = 1` (XPM) a mano con `-L xpm`, 8 casos idénticos; 16 mutantes del RTL: los 14 no equivalentes detectados y los 2 equivalentes no; guardas en RTL y C++; los wrappers elaboran en XSim).

**Verificado en C++ y XSim (paso 4, 2026-12-06), en un clon de `ab9694e` con los parches de los pasos 3 y 4:** el RTL de la `fft2d` contra el modelo ciclo a ciclo, todas las señales y los contadores internos en todos los ciclos: vm 35/35 (los 31 casos del modelo, 3 con `i_rst` a mitad de camino y 1 de tamaño completo, 801 / 384, 2 bobinas, primer `o_valid` en 524 845); gtest 46/46 y sim 35/35; el modelo 1D con `i_rst` da los mismos vectores que antes (510 archivos) y su gtest 102/102; mutaciones del reset: RTL 6/7, modelo 7/8, el que queda es equivalente (H41).

**No verificado:**
- ~~la `fft2d` sin sintetizar ni implementar~~ (implementada el 2026-12-13: +0,362 ns a 200 MHz, [05 §5.7](05_verificacion.md));
- ~~nada sintetizado ni implementado (la URAM inferida, la cascada, el WNS, los LUT del generador son estimaciones)~~ (el `corner_turn` sí, 2026-12-06);
- ~~la latencia exacta de la `fft2d` con memoria~~ (verificada con el modelo el 2026-12-06: 524 845);
- la eficiencia de la DDR con trozos de 4 KiB y la tasa agregada de los tres puertos (medición 4b);
- los ~8 RAMB36 de los DMA;
- que los mapas calculados en el PS caigan solos en la grilla del hardware (razonamiento);
- UG901 (inferencia de URAM, cómo reparte Vivado los registros de la cascada) y DS925 no están en esta PC.
