# 2026-12-13: implementación de la `fft2d` y mapas de sensibilidad

*Explicación de la sesión del 2026-12-13, para leer en otra PC. El detalle y el registro quedan en la bitácora: [05 §5.7](../05_verificacion.md), [teoria_sense §6](../teoria_sense.md), [hallazgos H42](../hallazgos.md), [estado](../estado.md), [registro](../registro.md).*

---

## Paso 2: síntesis e implementación ✅

Las corrí en una copia de `819243c` en el scratchpad de la PC con Ubuntu, con `nice`. Vivado 2024.2, `xck26-sfvc784-2LV-c`, 200 MHz.

| Caso | WNS (ns) | WHS (ns) | Fmax (MHz) | LUT | FF | DSP | BRAM | URAM |
|---|---|---|---|---|---|---|---|---|
| `fft2d`, síntesis | +1,715 | — | 304 | 5760 | 2383 | 32 | 0 | 64 |
| **`fft2d`, implementación** | **+0,362** | +0,010 | **215,6** | 5680 | 2385 | **32** | 0 | **64** |
| `unfold` *half-up*, implementación | +0,978 (antes +1,032) | | 249 | 492 | 321 | 8 | 0 | 0 |
| `unfold` convergente, implementación | +0,845 (antes +0,768) | | 241 | 598 | 331 | 8 | 0 | 0 |

- **La `fft2d` cierra a 200 MHz con 0,36 ns de margen** (7 % del período).
- **Pasan los límites:**
  - exactamente 32 DSP, o sea que cargaron las 4 ROM de twiddles;
  - 64 URAM, el 100 % del chip;
  - 0 BRAM.
- **Los recursos son la suma de las partes:** 2985 (núcleo 1024 / 801) + 2415 (núcleo 512 / 384) + 301 (`corner_turn`) = 5701 LUT, contra 5680 integrados. La integración no agregó lógica.
- **Camino crítico, el mismo tipo que en el núcleo de 512 solo:**
  - arranca en la dirección de la línea de retardo de la BF2I escalada (unidad 3 del núcleo 2, máscara 384);
  - sigue por la LUTRAM, la suma con redondeo (4 CARRY8) y la saturación;
  - termina en la entrada A del DSP del `cmul`;
  - 3,92 ns, con 65 % de ruteo.
- **Contra el núcleo solo:** cerraba con +0,540 ns, e integrado con +0,362. Se perdieron 0,18 ns, lo que habíamos estimado (~+0,2 ns). No miré el *floorplan* para ver de dónde vienen.
- **`unfold`:** el AND del reset en el CE de la etapa 4 no se nota.
  - El camino crítico es el mismo de antes: registro P del DSP → redondeo y saturación → CE de `r_m`.
  - Las diferencias (±0,08 ns) son variación de la herramienta.

Con esto queda cerrado el paso 5 del plan de la FFT 2D.

---

## Paso 3: mapas de sensibilidad

### Teoría

*Las fórmulas están en LaTeX: se ven con la vista previa de VS Code (`Ctrl+Shift+V`) o en GitHub.*

**1. Qué es un mapa.** La imagen de la bobina $l$ es el objeto $m$ multiplicado por la sensibilidad $C_l$ de esa bobina, más ruido:

$$
I_l(\mathbf{r}) = C_l(\mathbf{r})\, m(\mathbf{r}) + n_l(\mathbf{r})
$$

- SENSE no necesita $C_l$ en unidades absolutas. Si todos los mapas se multiplican por la misma función $h(\mathbf{r})$, la reconstrucción da $m / h$.
- Lo que importa es la relación **entre** bobinas en cada píxel.
- Como el hardware saca $\lvert \hat{m} \rvert$ con el CORDIC, la fase de $h$ desaparece.

**2. RSS del centro del k-space.**

1. Del k-space **completo** se toma un bloque central de $c_{\text{PE}} \times c_{\text{RO}}$ muestras, con ventana de Hann. En un equipo sería un *pre-scan* de calibración; en fastMRI uso el centro del dato completo.
2. Se rellena con ceros a 1024 × 1024 y se hace la IFFT. Salen imágenes de baja resolución de cada bobina, $I_l^{\text{low}}$, sin plegado.
3. Se normaliza por la raíz de la suma de cuadrados (RSS):

$$
s_l(\mathbf{r}) = \frac{I_l^{\text{low}}(\mathbf{r})}{\sqrt{\displaystyle\sum_{l'} \left\lvert I_{l'}^{\text{low}}(\mathbf{r}) \right\rvert^2}}
$$

Por qué anda:

- **El objeto se cancela en el cociente.** Como $C_l$ es suave, $I_l^{\text{low}} \approx C_l\, m^{\text{low}}$, y queda

  $$
  s_l \approx \frac{C_l\, e^{j\varphi_m}}{\lVert C \rVert}
  $$

  Es el mapa verdadero dividido por una $h = \lVert C \rVert\, e^{-j\varphi_m}$ común a todas las bobinas, así que por el punto 1 sirve. La fase del objeto, $\varphi_m$, queda adentro del mapa y se va con la magnitud.
- **La suma de los cuadrados vale 1 en cada píxel:**

  $$
  \sum_l \lvert s_l(\mathbf{r}) \rvert^2 = 1
  $$

  Eso tiene dos consecuencias:
  - SENSE sin acelerar, con estos mapas, da la RSS. La referencia natural es entonces la RSS del dato completo.
  - La diagonal de $S^{\mathsf{H}}S$ vale 1. Por eso "$\lambda = 10^{-4} \times$ mediana de $\operatorname{diag}(S^{\mathsf{H}}S)$" es directamente $\lambda = 10^{-4}$, con la mediana tomada adentro de la máscara.
- **La ventana de Hann** evita el *ringing* que mete el corte abrupto del k-space.
- **$c_{\text{RO}} = 2\, c_{\text{PE}}$** porque fastMRI tiene el RO sobremuestreado × 2. Así la resolución física es la misma en los dos ejes.

**3. La máscara (lo más importante).**

- **El problema.** Afuera del objeto, $s_l$ es ruido dividido por su propia norma: un vector de norma 1 sin sentido físico.
  - *Corrección:* en la bitácora decía que afuera "la división se va al infinito". No es así: la norma del vector de mapas vale 1 en todos lados. El problema es que ese vector no significa nada.
  - SENSE lo toma en serio. Si un píxel del cerebro se pliega sobre uno de aire, resuelve dos incógnitas donde hay una.
  - Si los dos vectores de mapa se parecen, el sistema 2 × 2 queda mal condicionado y $g$ sube.
- **Con máscara,** $s_l = 0$ afuera.
  - Esa columna de $S$ es nula, y con $\lambda > 0$ el compañero sale 0.
  - Queda una sola incógnita, y $g = 1$.
- **Cómo se arma:**
  1. RSS de baja resolución $> \tau \cdot$ máximo;
  2. se rellenan los huecos;
  3. se dilata $d$ píxeles.
- **Dos errores posibles:**
  - **cortar objeto** ($\tau$ alto): ese píxel no se reconstruye, y su señal se va al compañero;
  - **dilatar de más:** el borde agregado es aire con mapas sin sentido, y vuelve el problema de arriba.

**4. La grilla del hardware.** Como vimos en F5, la IFFT sin *shifts* sobre el k-space centrado de fastMRI entrega, para cada bobina,

$$
y_{hw}[x, p] = \frac{1}{1024}\, (-1)^{x + p} \left( \tilde{I}[x, p] + \tilde{I}[x, p + 512] \right),
\qquad \tilde{I} = \operatorname{ifftshift}(I)
$$

- Por eso los mapas van como $S_{hw} = \operatorname{ifftshift}(S)$, en los dos ejes.
- Si el PS calcula los mapas con la misma IDFT sin *shifts*, salen $(-1)^{x+y}\, \operatorname{ifftshift}(S)$.
  - Ese signo es el mismo para las 8 bobinas y para las dos réplicas: $p$ y $p + 512$ tienen la misma paridad.
  - La magnitud de la imagen no cambia.
- En la bitácora esto estaba marcado como "razonamiento, no simulado"; ahora está verificado.

### Cómo lo verifiqué

**Datos:** NumPy, con 4 cortes de fastMRI *brain val*:

| Archivo | Corte | Contraste | Campo | Bobinas | Matriz guardada |
|---|---|---|---|---|---|
| `AXT2_209_2090346` | 8 | T2 | 3 T | 14 | 768 × 396 |
| `AXFLAIR_200_6002581` | 7 | FLAIR | 3 T | 20 | 640 × 320 |
| `AXT1POST_205_2050004` | 6 | T1 con contraste | 1,5 T | 16 | 640 × 320 |
| `AXT1_202_6000303` | 8 | T1 | 1,5 T | 16 | 640 × 272 |

**La cadena:**
1. `fastmri_prep.py`: blanqueo, 8 bobinas virtuales y relleno a 1024 × 1024.
2. Líneas pares de PE (Af = 2).
3. IFFT 2D sin *shifts*, la del hardware.
4. $U$ por $LDL^{\mathsf{H}}$ con `unfold_ref.py`.
5. La imagen, de vuelta a la grilla centrada.

Todo en `double`, sin cuantizar: mide los mapas, no el hardware.

**Qué medí:**
- NRMSE de $\lvert \hat{m} \rvert$ contra la RSS del dato completo, adentro del cerebro.
- $g$ en todo el cerebro, y aparte en el **solape**: la parte del cerebro que se pliega sobre cerebro.
  - El solape es el 16–43 % del cerebro.
  - El resto se pliega sobre aire, porque el cerebro ocupa el 61–74 % del FOV en PE.
- Para separar ruido de error, paso por la misma $U$ una realización de ruido puro con las mismas muestras medidas.

**Controles de la cañería, en los 4 cortes:**
- la relación de la grilla de arriba da residuo $3 \cdot 10^{-16}$, con el factor $1/1024$ exacto;
- con mapas sacados del mismo dato completo (crimen inverso a propósito), el NRMSE da 0,00 %;
- los mapas hechos con la IDFT sin *shifts* coinciden con $(-1)^{x+y}\, \operatorname{ifftshift}(S)$ (diferencia 0,0) y dan la misma imagen.

### Resultados

Rangos sobre los 4 cortes. Mapas RSS con c = 24, salvo que la fila diga otra cosa.

| Mapas | NRMSE | g medio | g p99 | g máx. | g en el solape |
|---|---|---|---|---|---|
| Sin máscara | 4,4–9,3 % | 1,37–1,72 | 4,0–4,9 | **5,4–6,7** | 1,02–1,06 |
| **Máscara τ = 0,05, d = 8** | **2,2–5,2 %** | **1,01–1,02** | 1,06–1,17 | 1,15–1,71 | 1,02–1,06 |
| Máscara τ = 0,05, d = 16 | 2,2–5,2 % | 1,01–1,03 | 1,10–1,38 | 1,42–2,72 | igual |
| Máscara τ = 0,20, d = 0 (ajustada) | 2,2–5,7 % | ≈ 1 | — | — | en el T2 cortó el 1,2 % del cerebro y el NRMSE subió de 3,6 a 4,4 % |
| c = 16 / 32 / 48 (τ = 0,05, d = 8) | c = 16: +0,1 a +0,2 puntos; c = 32 y 48: −0,03 a −0,1 | | | | |

**Cómo leerla:**

- **Sin máscara es malo.**
  - $g$ llega a 5–7 justo donde no hay nada que desplegar: cerebro sobre aire.
  - En el solape, $g$ es 1,02–1,06: las 8 virtuales separan bien dos réplicas a medio FOV de distancia.
- **Con máscara, $g \approx 1$ en casi todo el cerebro.**
  - Dilatar de 0 a 8 píxeles da lo mismo; con 16, el $g$ máximo sube por el borde de aire.
  - $c = 24$, lo que usa fastMRI con ESPIRiT, alcanza.
  - $\lambda = 0$ y $\lambda = 10^{-4}$ dan igual sin máscara; con máscara hace falta $\lambda > 0$ (H25).
- **Lo que queda (2–5 %) no es error de los mapas: son fantasmas del propio dato.**
  - En las filas de RO que cruzan el cerebro, el aire tiene 1,4–1,5 veces la RSS del ruido puro; en las filas sin cerebro, 1,0. Es señal de movimiento y flujo repartida a lo largo de PE.
  - Con $R = 2$, lo que hay en el aire a medio FOV cae sobre el cerebro: entre el 2,5 y el 5,6 % de la norma del cerebro, contra 1,4–2,6 % si fuera solo ruido.
  - La referencia deja esos fantasmas en el aire; SENSE los pone encima del cerebro.
  - El ruido solo explica 1,2–2,5 %: es el $\sqrt{2}$ de medir la mitad de las líneas, con $g \approx 1$.

### Qué no verifiqué

- **ESPIRiT:** `sigpy` no está en el venv.
  - Con $g \approx 1$ le queda poco para mejorar: a lo sumo, el error de los mapas en el solape, que no separé del resto.
  - Lo dejaría como comparación opcional; para eso habría que instalar `sigpy` en el venv.
- **Solo son 4 cortes:** $\tau$, $d$ y $c$ hay que fijarlos con los 394.
- **Movimiento entre la calibración y las tramas:** no lo medí. La máscara dilatada da margen, pero no sé cuánto.
- **Nada cuantizado:** el $U''$ de 16 bits y el hardware todavía no entran.

### Propuesta (⏳ a aprobar)

- **Mapas:** RSS del centro, $c_{\text{PE}} = 24$ ($c_{\text{RO}} = 48$), con ventana de Hann.
- **Máscara:** $\tau = 0{,}05$, con relleno de huecos y $d = 8$.
- **$\lambda$:** $10^{-4}$.
- **Grilla:** $S_{hw} = \operatorname{ifftshift}(S)$.
- **ESPIRiT:** afuera por ahora.

Si se aprueba, lo siguiente es código, en este orden:

1. `model/smaps.py`, con los mapas, la máscara y un self-test, como parche.
2. Correrlo en los 394 cortes para fijar $\tau$, $d$ y $c$. El criterio sería cero píxeles de cerebro cortados y el menor $g$ p99.
3. La cadena completa con datos reales: $U''$ de `ps_sense` → modelo bit a bit de `fft2d`, `unfold` y CORDIC → error y SNR contra la referencia.

Los scripts del estudio (`smaps_study.py`, `smaps_regions.py`) y sus salidas están en `~/mri-fpga-wip/smaps/` de la PC con Ubuntu, fuera del repo.

---

## Panorama del proyecto (2026-12-13)

### Qué logramos

**Cómputo en la PL: todos los bloques del camino de datos están hechos.** Cada uno tiene modelo bit a bit, RTL verificado ciclo a ciclo contra el modelo, e implementación a 200 MHz:

| Bloque | Qué es | Margen a 200 MHz |
|---|---|---|
| Núcleo FFT 1D R2²SDF | parametrizable; máscaras 801 / 384; redondeo convergente | +0,47 / +0,54 ns |
| `corner_turn` | transpuesta in situ en las 64 URAM | +1,59 ns |
| **`fft2d`** | dos núcleos + `corner_turn`, con `i_rst`; implementada hoy | **+0,36 ns** |
| `unfold` | MAC de desplegado, 8 DSP, con `i_rst` | +0,85 ns |
| `cordic_mag` | magnitud, n = 12, G = 5 | +2,74 ns |

**Arquitectura cerrada (F1–F10):**
- un carril por bloque, con la FFT de la trama n + 1 en paralelo con el desplegado de la n;
- **una trama cada 20,97 ms**, o sea 47,7 tramas/s teóricas contra las 20 pedidas;
- nada de *shifts* en el camino de datos (F5).

**Software del PS:** `ps_sense` calcula $U''$ ($LDL^{\mathsf{H}}$, Tikhonov, escalas, buffer) en C++, bit a bit igual a la referencia de Python. Corre en la PC y en el A53 (qemu).

**Precisión, estudiada y cerrada:**
- anchos de cada etapa;
- redondeo convergente (sin sesgo);
- un exponente común para $U''$;
- CORDIC con menos de 1 LSB de error.

**Datos reales (fastMRI, 25 archivos, 394 cortes):**
- **16 bits de entrada alcanzan** (H38);
- máscaras 801 / 384 con la regla B de $g_l$, sin saturaciones (H39);
- método de mapas estudiado hoy (H42).

**Placa:** v0 con DMA en lazo (DDR → FIFO → DDR) y un puerto HP medido: 1586 MB/s, el 99 % del teórico.

**Infraestructura:**
- gtest → sim → vm → síntesis → implementación, con un JSON por módulo;
- pruebas de mutaciones;
- la bitácora como base del informe.

### Porcentaje de avance: ~55 %

Es una estimación mía, con pesos que puse yo según el esfuerzo de cada parte. No sale de ninguna medición:

| Área | Peso | Hecho | Aporta |
|---|---|---|---|
| Teoría, precisión y arquitectura | 15 % | ~95 % | 14 |
| Modelos de toda la cadena (Python y C++) | 10 % | ~95 % | 9,5 |
| RTL de cómputo (FFT 1D, `fft2d`, `corner_turn`, `unfold`, CORDIC), verificado e implementado | 20 % | 100 % | 20 |
| RTL de "pegamento" (AXI-Stream, coil reorder, escritor de la imagen, lectura de U″, `sense_ctrl`) | 10 % | ~5 % (diseñado en papel) | 0,5 |
| Datos reales (preprocesamiento, ruido, máscaras, mapas, λ, cadena completa, SNR) | 10 % | ~60 % | 6 |
| Software del PS (U″, Vitis, tiempo en el A53) | 5 % | ~60 % | 3 |
| Integración en placa (block design, DMA, v1, `fft2d` en placa, cadena completa, fps, video) | 20 % | ~10 % | 2 |
| Escritura de la tesis | 10 % | ~20 % (la bitácora como base) | 2 |
| **Total** | 100 % | | **~57 %** |

**Ojo:** en tiempo de calendario, el 45 % que falta probablemente lleve **más** que la mitad del tiempo. Lo que queda es integración en placa, que es lo menos predecible: los errores aparecen recién ahí y cada iteración cuesta más que en simulación.

### Qué falta

1. **Mapas:** aprobar el método, `model/smaps.py`, y fijar $\tau$, $d$ y $c$ con los 394 cortes.
2. **Cadena completa con datos reales** (en `double` y bit a bit):
   - elegir $\lambda$, $E$ y `NB_U` con los mapas reales;
   - medir $g$, SNR y error contra la referencia;
   - definir el criterio de aceptación de la imagen.
3. **RTL de pegamento:**
   - wrapper AXI-Stream con la FIFO de 2 filas (el núcleo no tiene *backpressure*);
   - coil reorder (ping-pong en BRAM);
   - lectura de $U''$ desde la DDR;
   - escritor de la imagen (direcciones con el XOR de F5);
   - `sense_ctrl` (registros AXI-Lite: D, arranque, estado).
4. **Placa:**
   - medición 4b: ancho de banda agregado con varios puertos HP;
   - a qué velocidad quedó la DDR (H30: probablemente 2133 MT/s);
   - después v1 (un núcleo en el camino de datos), la `fft2d` en placa, la cadena completa, fps medidos y comparación contra Python.
5. **PS:**
   - decidir bare-metal, PetaLinux o PYNQ;
   - integrar `libps_sense` en Vitis;
   - medir el tiempo de $U''$ en el A53.
6. **Demostración como video:** *framebuffer*, conversión a 8 bits y salida DisplayPort o HDMI (el camino está sin confirmar).
7. **Tesis:** esqueleto, figuras y redacción.
8. **Pendientes chicos:**
   - tolerancia del gtest igual a la cota B;
   - caso de gtest con espectro tipo k-space;
   - revisar `tile_transpose`;
   - el default de `CASCADE_HEIGHT` en los wrappers de `corner_turn`.

### Puntos peligrosos

1. **Integración en placa (el mayor).** Todo lo de la PL está verificado solo en simulación. En la placa corrió únicamente el lazo de DMA de v0. Los riesgos típicos están ahí:
   - el DMA que se frena a mitad de una fila: el núcleo exige N muestras seguidas, por eso la FIFO de 2 filas;
   - resets, relojes y caché del PS.
2. **Ancho de banda agregado de la DDR, no medido.** Corren a la vez el k-space de entrada, $A_l$ de ida y de vuelta, $U''$ (1,6 GB/s) y la imagen, por varios puertos HP. Medimos un solo puerto, y la DDR probablemente está a 2133 MT/s, no a 2400. Si no alcanza, se cae el objetivo de 20 fps o hay que achicar $U''$.
3. **Margen de timing al integrar todo.**
   - La `fft2d` sola cierra con +0,36 ns. Con `unfold`, CORDIC, DMA, interconexión y las 64 URAM al 100 %, la ubicación se complica y el margen puede desaparecer.
   - No queda ni una URAM libre: lo que falte de memoria va a BRAM (el coil reorder solo son ~16 RAMB36).
4. **El "20 fps a 1024 × 1024".** Ningún escáner adquiere 512 líneas cada 50 ms. Hay que presentarlo como *throughput* de reconstrucción y hablarlo con el asesor (la reunión todavía no pasó).
5. **Software del PS sin decidir** (bare-metal, PetaLinux o PYNQ). Cambia cómo se mueven los buffers y cómo se controla todo; cuanto más tarde se decida, más se rehace.
6. **Calidad de imagen con datos reales sin criterio.** Hoy el error contra la referencia está entre 2 y 5 %, dominado por fantasmas del propio dato. Falta definir contra qué y con qué métrica se da por buena la imagen del hardware.
7. **Salida de video sin confirmar:** el camino DisplayPort / HDMI del KV260 sale del PS y hay que verificarlo con UG1089 y el esquemático. Y para mostrar imágenes de fastMRI hay que respetar el DUA.

### Resumen

| Área | Estado | Avance | Riesgo |
|---|---|---|---|
| Teoría, precisión y arquitectura | cerrada (F1–F10, anchos, redondeo, CORDIC) | ~95 % | bajo |
| Modelos bit a bit | toda la cadena; falta `smaps.py` | ~95 % | bajo |
| RTL de cómputo | 5 bloques verificados e implementados a 200 MHz | 100 % | bajo (margen de la `fft2d`: 0,36 ns) |
| RTL de pegamento | diseñado en papel, sin código | ~5 % | medio |
| Datos reales | 16 bits OK, máscaras OK, mapas estudiados; falta la cadena completa | ~60 % | medio (criterio de calidad) |
| Software del PS | `ps_sense` OK; falta Vitis, tiempo y decidir el SO | ~60 % | medio |
| Integración en placa | v0 y un puerto medido | ~10 % | **alto** (DDR agregada, timing integrado, bring-up) |
| Demostración como video | idea definida, sin camino confirmado | ~0 % | medio |
| Tesis (escrita) | bitácora como base | ~20 % | medio (tiempo) |
| **Total** | | **~55 %** | |
