# Hallazgos

*Parte de la bitácora de la tesis. Índice general: [bitacora.md](bitacora.md).*

Los descubrimientos que cambiaron el diseño o que hay que poder defender en la tesis. Cada uno dice **qué se encontró**, **cómo** (la herramienta o el experimento), **qué consecuencia tuvo** y **dónde está el detalle**. Cuando aparece uno nuevo, se agrega acá y en la sección que corresponda.

---

## Escalado y precisión

**H1. Dividir por 2 en todas las etapas destruye la imagen** (antes del 2026-10-10)
Con ½ en las 19 etapas de la IFFT 2D, el pico del Shepp-Logan quedaba en 0,9 LSB. El crecimiento real de la señal es de +3,87 bits pico, así que alcanzan 4 etapas escalando.
*Consecuencia:* `SCALE` por mariposa y `SCALE_MASK` en el núcleo. *Detalle:* [04 §4.5](04_precision.md).

**H2. Calcular todo sin redondear no entra y no serviría: la pared es la entrada** (2026-10-10)
Sin redondear, el ancho crece hasta 167 bits: 818 MiB por trama (17,15 GB/s, el 89 % de la DDR). Y con entrada de 16 bits el techo es 70,50 dB igual: un datapath de 20 bits ya llega a 70,32.
*Consecuencia:* datapath de 20 bits, twiddles de 18, puertos y memoria de 16. Lo que decide la calidad es el ancho de la entrada (y eso, el SNR de los datos reales). *Detalle:* [04 §4.3](04_precision.md).

**H3. Datos y twiddles tienen techos independientes, y el twiddle necesita ~4 bits menos** (2026-10-10)
Mapa de SQNR datos × twiddle con el modelo bit-exacto: manda el menor de los dos techos; cada uno sube ~6 dB por bit. El error del dato es absoluto y se amplifica aguas abajo; el del twiddle es relativo a una señal que ya viene atenuada en el mismo factor.
*Detalle:* [04 §4.2](04_precision.md).

**H4. Cota de peor caso del error de salida** (2026-10-12)
Suma de los errores de cada redondeo propagados por el resto de la FFT (lineal). Monte Carlo con ruido, tonos, DC y espectros al azar: nunca se superó, el margen mínimo fue 2,4 veces.
*Consecuencia:* tolerancia del gtest (⏳ reemplazar el `5e-3` fijo). *Detalle:* [04 §4.7](04_precision.md).

**H5. Con escalado completo, la SQNR cae ~6 dB cada vez que se duplica el lado** (2026-10-24)
Shepp-Logan 64 / 256 / 512: 47,6 / 36,5 / 30,7 dB. Por Parseval la energía de salida dividida por N² no depende de N, pero el ruido de redondeo crece con la cantidad de muestras.
*Consecuencia:* en la IFFT de SENSE se usan máscaras parciales. *Detalle:* [05 §5.7](05_verificacion.md).

**H6. En 2D lo que decide es cuántas etapas dividen y el margen, no cuáles** (2026-10-18)
Barrido exhaustivo con el fantoma (375 máscaras de la pasada 1, 46 de la 2): con el mismo S y sin saturar, la imagen cambia menos de 0,03 dB. Normalizar cada bobina a su propio pico da +1,9 dB gratis (la ganancia se compensa en U).
*Consecuencia:* máscaras provisorias 801 / 384 (51,12 dB con convergente, 51,03 en *half-up*; ≥ 6,5 dB de margen), normalización por bobina. ⏳ Validar con datos reales. *Detalle:* [04 §4.8](04_precision.md).

**H7. Entre pasadas se sabe exacto qué hay, y dividir al principio de cada pasada lo hace seguro** (2026-10-25)
Después de cada pasada de la ida y vuelta, el contenido es una FFT conocida por una potencia de 2, así que se puede calcular el mínimo de divisiones en cada frontera. Con las divisiones al principio, el pico de cualquier etapa interna queda acotado por el de la entrada o el de la salida de la pasada (demostrado y verificado en float y bit a bit); dividir al final satura.
*Consecuencia:* +18 dB en Shepp (54,3 contra 36,5); regla para los casos de ida y vuelta. *Detalle:* [04 §4.12](04_precision.md), [teoria_fft §6](teoria_fft.md).

## Redondeo

**H8. El redondeo *half-up* tiene sesgo** (2026-10-17)
En el gráfico de fase, los bins sin señal solo tomaban 0, π/4 y π/2: el error nunca era negativo. Al dividir por 2, la mitad de las veces el resultado queda justo en el medio, y *half-up* siempre sube: +¼ LSB por etapa en promedio. En 16 bits es casi la mitad del error.
*Detalle:* [04 §4.6](04_precision.md).

**H9. En 2D el sesgo no se reparte: se amontona en un punto** (2026-10-21 y 2026-10-25)
La transformada de una constante es un pico. En SENSE: la fila p = 0 de la imagen plegada tiene +7,5 LSB de error medio (contra +0,055 en el resto), y después del desplegado es una línea horizontal en el medio de la imagen. En la ida y vuelta: un pico de ~4 000 LSB en el píxel (0, 0).
*Detalle:* [04 §4.6](04_precision.md), [04 §4.12](04_precision.md).

**H10. Dos tercios del sesgo los pone el `cast` de salida, no las mariposas** (2026-10-26)
Midiendo punto por punto en el modelo bit a bit: convergente solo en las mariposas deja +5,6 de los +7,5 LSB de la fila p = 0; con convergente también en la salida baja a +0,02. El `cmul` no aporta (descarta 17 bits: un empate exacto casi nunca pasa).
*Consecuencia:* `ROUND_CONV` en mariposas y salida, no en el `cmul`. *Detalle:* [04 §4.6](04_precision.md).

**H11. En imágenes sintéticas, parte del error no es sesgo sino correlación con la señal** (2026-10-26)
En el seno y los anillos, el error en (0, 0) no baja con el convergente. No son los twiddles (con 24 bits da lo mismo). Se explica exacto por la media del error del espectro, y con un redondeo aleatorio (sin sesgo e independiente de la señal) baja a ~48 LSB.
*Consecuencia:* la medida del redondeo es Shepp y el fantoma, no el seno ni los anillos; con datos reales el ruido térmico hace de *dither*. *Detalle:* [04 §4.6](04_precision.md).

**H12. El redondeo convergente saca el sesgo, y en 16 bits además baja el error** (2026-10-26)
En el núcleo: sesgo de ~+0,06 a ~0 LSB en todos los casos (incluidas las máscaras de SENSE). Con datapath de 16 bits el error rms baja de ~1,0 a ~0,66 LSB (−3,7 dB); con 20 bits casi no cambia. En la `fft2d`: fila p = 0 del fantoma de +1,1 a +0,06 LSB; (0, 0) de Shepp 256 de 729 a 3 LSB y error máximo de 22,9 a 6,4 LSB.
*Consecuencia:* `ROUND_CONV = 1` por default (2026-11-15). *Detalle:* [04 §4.6](04_precision.md).

## Arquitectura y timing

**H13. Karatsuba no cierra** (antes del 2026-10-17)
El multiplicador complejo de 3 productos queda con WNS −0,918 ns a 200 MHz: las sumas extra van en fábrica, sobre el camino crítico. El directo (4 DSP, suma y resta adentro de los DSP) da 211 MHz.
*Detalle:* [03 §3.2](03_fft_r22sdf.md), [teoria_fft §7.3](teoria_fft.md).

**H14. El cuello de botella era sacar el producto del DSP sin registrar** (2026-10-17)
Después del ruteo, la configuración elegida cerraba con 50 ps: DSP sin PREG → redondeo en fábrica. Un registro antes del redondeo (Vivado lo absorbe como PREG) sube el margen a 0,903 ns, por 168 FF y 4 ciclos de latencia.
*Consecuencia:* `CMUL_PIPE = 1` por default (2026-10-18). El camino crítico pasó a la línea de retardo de la primera mariposa. *Detalle:* [05 §5.6](05_verificacion.md).

**H15. La IFFT sale gratis del mismo núcleo** (2026-10-18)
swap(FFT(swap(X))) = N·IFFT(X), con swap = cruzar real e imaginaria. Error 0; en hardware son cables.
*Detalle:* [teoria_fft §5](teoria_fft.md).

**H16. N = 512 (log₂N impar) entra en la misma estructura** (2026-10-18)
Las unidades R2² hasta M = 8 más una etapa radix-2 final sin twiddle. Usa los mismos 4 multiplicadores que N = 1024.
*Detalle:* [03 §3.1](03_fft_r22sdf.md).

**H17. El datapath 2D no necesita hardware de reordenamiento** (2026-10-18)
El orden bit-reversed de cada pasada es una permutación: la pasada 2 trabaja columna por columna y el desplegado es punto a punto, así que alcanza con guardar U en el mismo orden. Con k-space centrado la magnitud no cambia, así que tampoco hacen falta *shifts*.
*Detalle:* [03 §3.8](03_fft_r22sdf.md).

**H18. Las máscaras de SENSE y el convergente cierran a 200 MHz** (2026-10-26)
801 (N = 1024) y 384 (N = 512): +0,565 y +0,687 ns en *half-up*, +0,468 y +0,540 ns en convergente. El convergente cuesta 0,10–0,15 ns y ~15 LUT; la síntesis no lo distingue, aparece recién con el ruteo. El camino crítico es la mariposa escalada que alimenta un DSP.
*Detalle:* [05 §5.6](05_verificacion.md).

## Sistema, memoria y placa

**H19. El desplegado cuesta tanto como la FFT** (estudio de arquitectura, octubre de 2026)
8,39 M MAC por trama, igual que las muestras de la FFT 2D. Paralelizar solo la FFT no alcanza: hacen falta ~4 carriles de cada uno para 21 ms por trama.
*Detalle:* [02](02_arquitectura.md).

**H20. Los coeficientes de desplegado pesan el doble que las imágenes** (2026-10-21)
U'' son 32 MiB por trama (32 MiB × 20 fps = 640 MiB/s = 671 MB/s), contra 16 MiB de imágenes plegadas. Es el mayor riesgo de ancho de banda.
*Detalle:* [02](02_arquitectura.md), [04 §4.10](04_precision.md).

**H21. El pico de la DDR es 19,2 GB/s, no 17,07** (2026-10-17)
DS987: DDR4-2400 de 64 bits. El 17,07 que se venía usando coincide con una DDR4-2133. ⏳ Verificar a qué velocidad la configura el PS.
*Detalle:* [02](02_arquitectura.md). → Ver H30: nuestros diseños la configuran, muy probablemente, a 2133.

**H22. Un puerto HP rinde el 99 % del teórico, pero las transferencias chicas no** (bring-up, antes del 2026-10-10)
1586 MB/s de 1600 a 100 MHz con 128 bits; la mitad del pico se alcanza recién con ~3 KiB (N½), y el *flush* de caché es el 19 % del tiempo.
*Consecuencia:* buffers no cacheables; el *corner-turn* por DDR necesita bloques bastante más grandes que 3 KiB. *Detalle:* [07](07_integracion.md).

**H23. El núcleo acepta huecos entre tramas, pero no dentro de una trama** (2026-10-26)
Verificado en el RTL con 0, 1, 3, 5 y 100 ciclos entre tramas. Dentro de una trama, si `i_valid` cae, se reinicia el contador de la primera etapa.
*Consecuencia:* entre el DMA y el núcleo hace falta una FIFO de una fila entera. *Detalle:* [05 §5.7](05_verificacion.md), [07 §5](07_integracion.md).

**H30. La DDR de nuestros diseños corre, muy probablemente, a 2133 MT/s y no a 2400** (2026-11-16) 🟡
Se pidió DDR4-2400 (`PSU__DDRC__SPEED_BIN = DDR4_2400R`, controlador a 600 MHz), pero Vivado dejó el controlador en 533,33 MHz. La cuenta, con la referencia de 33,333 MHz:

```
VCO del DPLL   = 33,333 MHz × 64 (FBDIV)   = 2133,3 MHz
DPLL           = 2133,3 / 2 (DIV2)         = 1066,7 MHz
controlador    = 1066,7 / 2 (DIVISOR0)     =  533,33 MHz
DRAM (PHY 2:1) = 2 × 533,33                = 1066,7 MHz  →  2133 MT/s × 8 B = 17,07 GB/s
```

La relación PHY : controlador es 2 : 1 (UG1085 v2.5, `MEMC_FREQ_RATIO = 2`, §17; divisor en la Figura 37-6, cap. 37). Para 2400 haría falta el controlador a 600 MHz. El DPLL también alimenta TOPSW_MAIN (533,33 MHz), lo que probablemente explica por qué Vivado lo dejó así.
*Cómo se vio:* en la PC con WSL2 (revisión de la documentación), en `bringup/v0/build_block_design.tcl` y en los hwh de v0, v1 y v1.1. En la PC con Ubuntu (2026-11-16) se confirmó con los archivos generados de v0, que no están versionados: el hwh (`FBDIV = 64`, `DIV2 = 1`, `DDR_CTRL__DIVISOR0 = 2`, `DDR_CTRL__ACT_FREQMHZ = 533.328003`, `SRCSEL = DPLL`, `PSS_REF_CLK = 33.333`), **lo que escribe el FSBL** (`psu_init.c`: `DPLL_CTRL` ← `0x14000`, o sea FBDIV = 0x40 y DIV2 = 1; `DDR_CTRL` ← DIVISOR0 = 2, SRCSEL = DPLL) y el resumen `psu_init.html` (DDR_CTRL: pedido 600, real 533,328).
*Consecuencia:* el presupuesto se hace con 17,07 GB/s (la fase de FFT con P = 4 usa el 37 %; contra 19,2 sería el 33 %). ⏳ Confirmarlo en la placa (leer `DPLL_CTRL` y `DDR_CTRL` por JTAG, o en el paso 4b) y decidir si se reconfigura el DPLL. *Detalle:* [02](02_arquitectura.md), [07 §1](07_integracion.md).
**H34. El XCK26 en el SFVC784 tiene 186 pines de I/O de PL: un arnés de síntesis con los buses enteros de `unfold` no entra** (2026-11-19)
`unfold` con los defaults tiene 195 bits de puertos. *Cómo se vio:* el agente del RTL de `unfold` lo contó por banco (HD 43/44/45: 24 + 24 + 22; HP 64/65/66: 42 + 42 + 32) y Claude lo confirmó contando los pines `IO_*` de PL en `data/parts/.../ibis/pkg/xck26_sfvc784.pkg` de Vivado 2024.2: 186.
*Consecuencia:* los arneses de `unfold` serializan la entrada (16 bits por ciclo) y pliegan la salida con XOR (43 pines); los de módulos futuros con buses anchos van igual (o se implementan fuera de contexto).

**H36. Con la convención de fastMRI, el hardware sin *shifts* entrega la imagen con los cuadrantes cambiados, no solo con el signo** (2026-12-05)
fastMRI guarda K = fftshift(fft2(ifftshift(img))). La IFFT 2D del hardware (sin *shifts*) da entonces la imagen con los **cuadrantes cambiados** y el signo (−1)^(x+p). El check D de [03 §3.8](03_fft_r22sdf.md) ("centrado o no da igual") vale solo para K = fftshift(fft2(c)). *Cómo se vio:* script `s3` del agente de la FFT 2D. *Consecuencia:* los mapas tienen que estar en la grilla del hardware (S_hw = ifftshift(S)); salen así solos si el PS los estima con la misma IDFT sin *shifts* que el hardware (razonamiento, no simulado), y la imagen se escribe con x = br10(t1) ⊕ 512, y = br9(t2) + 512·(1 − a); con submuestreo en las líneas impares va un (−1)^a en U. Nada cambia en el datapath. *Detalle:* [diseno_fft2d.md](diseno_fft2d.md) F5, [datasets_reales §3](datasets_reales.md).

**H35. Los datos de entrada a 20 fps no entran por el Ethernet del KV260** (2026-12-05)
Una trama de entrada son 8 bobinas × 512 líneas × 1024 muestras × 32 bits = 16 MiB; a 20 fps, 320 MiB/s = 335,5 MB/s = **2,68 Gb/s**. El KV260 tiene un solo Ethernet de 10/100/1000 Mb/s (DS986 v1.1), y sus 4 USB 3.0 son de *host*.
*Consecuencia:* los 20 fps se miden con las tramas **precargadas en la DDR** (4 GB: entran cientos), y se presentan como *throughput* de reconstrucción, que es como conviene presentarlo de todos modos (riesgo de "qué significa 20 fps", [estado](estado.md)). *Detalle:* [07 §6](07_integracion.md), [datasets_reales §9.2](datasets_reales.md).

**H38. Con datos reales, la entrada de 16 bits alcanza: el ruido térmico queda en 3,4 LSB o más** (2026-12-05)
En 394 cortes de fastMRI brain (T2, FLAIR, T1; 3 T y 1,5 T), después de blanquear, comprimir a 8 virtuales y normalizar cada una a 0,9 de pico, el σ por componente de la virtual con más señal es de **3,40 LSB en el peor corte** (T2, 3 T, corte central; recortando el sobremuestreo del RO; 4,74 manteniéndolo), con mediana de ~10 LSB. Cuantizar a 16 bits agrega como mucho 0,03 dB de ruido. *Cómo se vio:* `model/noise_study.py`, con la corrección de Ψ por las columnas de PE que fastMRI rellena con ceros (sin ella σ sale chico: ×0,70 en el FLAIR) y control de la franja de aire. *Consecuencia:* se cierra la pregunta de §4.4: 16 bits de entrada (⏳ confirmar con Julián). *Detalle:* [datasets_reales §9.3](datasets_reales.md), [04 §4.4](04_precision.md).

**H39. Con datos reales, el peor crecimiento de la IFFT 2D lo ponen las bobinas que son casi todo ruido: ≈ √N_medidas, unos 52 dB; 801 / 384 satura** (2026-12-05)
El crecimiento de cada virtual es pico de la imagen / pico del k-space (la IFFT del hardware no divide por N). Con señal, el pico del k-space es el DC ≈ suma de la imagen y el crecimiento es la relación pico / promedio de la imagen: 20–35 dB. Con ruido (las virtuales débiles del SVD, o los cortes de arriba de la cabeza, con poco tejido), el k-space tiene su pico en ~4–5 σ y cada píxel suma N_med muestras de ruido (σ √N_med): el crecimiento es ≈ √N_med = √(768 · 198) = 390 = 51,8 dB más ~1 dB por los extremos. Medido en 394 cortes: mediana 34,2 dB, p95 49,8, **máximo 52,8 dB** (S total necesario: 6 en 262 cortes, 7 en 56, 8 en 30, **9 en 39**). El fantoma no tenía ruido, por eso 801 / 384 (S = 6) alcanzaba: con datos reales **satura en 322 de 394 cortes** (en el peor, el 80 % de las componentes de la pasada 2). *Cómo se vio:* `model/mask_real_study.py` (modelo bit a bit) y picos por etapa en float por virtual. *Consecuencia:* o máscaras para el peor caso (S = 9: la bobina con señal pierde 3 bits), o mantener 801 / 384 y bajar g_l solo en las virtuales que crecerían de más (las de ruido, donde sobra resolución); g_l ya se compensa en U''. Ver [datasets_reales §9.4](datasets_reales.md). **Decidido (Julián, 2026-12-06): mantener 801 / 384 y la regla B de g_l** (margen ≥ 28,6 dB en los 394 cortes, contra 15,7 con 845 / 168).

**H40. `cascade_height = 0` en una URAM inferida apaga la cascada; en `xpm_memory`, 0 deja decidir a Vivado** (2026-12-06)
Vivado 2024.2 con la memoria inferida y el atributo en 0: `Synth 8-5759 ... won't be implemented using URAM cascade chain`, las 64 URAM en paralelo y un mux 64:1 en la fábrica (2390 LUT, 9818 FF). Con 16 o 64: 4 cadenas o una, 200–300 LUT y FF. El mismo 0 pasado a `xpm_memory` dio 8 cadenas de 8. *Cómo se vio:* síntesis de `corner_turn` (Julián), log y reporte de mapeo de URAM. *Consecuencia:* `CASCADE_HEIGHT` explícito en el diseño (16 o 64, lo decide la implementación). UG901 no está en `books/amd-docs`: sale del log, no del manual. *Detalle:* [05 §5.9](05_verificacion.md).

**H41. Después de un reset, el núcleo 1D descarta solo un pedazo de trama si viene un hueco: el reset de un valid que lo alimenta puede ser redundante, y un test de reset con hueco no ve los contadores** (2026-12-06)
El contador de entrada de cada unidad (`r_di_count`) vuelve a 0 en cualquier ciclo sin `i_valid` (H23). En la `fft2d`, si `r_b2_valid` no se resetea, el ciclo después del reset entra una muestra de más al núcleo 2; pero el `corner_turn` (reseteado en el mismo flanco) no saca nada hasta tener una bobina entera escrita, el hueco limpia el contador y la salida queda idéntica, también en el RTL. Y al revés: con `i_valid = 0` en el ciclo del reset, un reset que no borra `r_di_count` pasaba los tests. *Cómo se vio:* mutaciones del reset de la `fft2d` (RTL en el vm, modelo en el gtest): el mutante sin reset de `r_b2_valid` no se detecta y, hasta poner `i_valid = 1` en el ciclo del reset, el de `r_di_count` tampoco. *Consecuencia:* los estímulos de reset llevan valid alto en el ciclo del reset y la entrada nueva sin hueco (trampa en [08](08_trampas.md)); el reset de `r_b2_valid` queda (es más claro y cuesta un FF), anotado como mutante equivalente. *Detalle:* [05 §5.7](05_verificacion.md).

## SENSE, desplegado y CORDIC

**H24. Un exponente común por sesión alcanza para U''** (2026-10-21)
U'' en 16 bits con un solo exponente para toda la tabla pierde 0,001 dB. El acumulador del MAC necesita NB_U + 20 bits y la suma no depende del orden.
*Detalle:* [04 §4.9](04_precision.md).

**H25. Con mapas enmascarados, sin regularizar falla el 83 %** (2026-10-21)
Donde los mapas se anulan, SᴴS es singular. Con Tikhonov λ = 10⁻⁴ no hay divisiones por cero y se pierde 0,02 dB.
*Consecuencia:* λ > 0 siempre (⏳ elegir el valor con datos reales). *Detalle:* [04 §4.10](04_precision.md), [teoria_sense §4](teoria_sense.md).

**H26. La magnitud mejora la SNR, y el CORDIC con n = 12 y 5 bits de guarda la calcula con menos de 1 LSB de error** (2026-10-21)
De 51,12 dB (complejo) a 52,03 dB (magnitud), con convergente (51,03 → 51,99 en *half-up*): se descarta la parte del error en cuadratura. Más iteraciones sin bits de guarda empeoran (n = 16 sin guarda: 15 LSB).
*Detalle:* [04 §4.11](04_precision.md), [teoria_cordic](teoria_cordic.md).

**H42. Mapas RSS sin máscara: g de 5 a 7 donde el objeto se pliega sobre aire. Con máscara, g ≈ 1, y lo que queda son fantasmas en PE del propio dato** (2026-12-13)
Con datos de fastMRI (4 cortes, R = 2, 8 virtuales) y mapas RSS del centro del k-space (c = 24, Hann):
- **Sin máscara:** NRMSE de 4,4 a 9,3 % y g medio de 1,4 a 1,7 (máximo de 5 a 7), pero en el solape (objeto sobre objeto) g es 1,02–1,06. El problema son los píxeles cuyo compañero cae en el aire: ahí el mapa es ruido normalizado, y SENSE resuelve dos incógnitas donde hay una.
- **Con máscara** (τ = 0,05 del máximo, d = 8): g medio 1,01–1,02 y NRMSE de 2,2 a 5,2 %.
- **El residuo es del dato:** en las filas de RO que cruzan el objeto, el aire tiene 1,4–1,5 veces la RSS del ruido puro (fantasmas de movimiento y flujo, a lo largo de PE). Con R = 2, eso cae sobre el objeto.
- **La grilla está bien** (F5): residuo 3·10⁻¹⁶ y 0,00 % con los mapas del dato completo. Estimar los mapas con la IDFT sin *shifts* da lo mismo.

*Cómo se vio:* NRMSE y g por región (solape / objeto sobre aire) y una realización de ruido puro con las mismas muestras para separar el ruido. *Consecuencia:* mapas RSS **con máscara** (λ > 0, H25); ESPIRiT no hace falta para R = 2. *Detalle:* [teoria_sense §6](teoria_sense.md).

**H43. Con un umbral relativo al máximo, la máscara de los mapas se queda con bandas de fantasmas en PE cuando el objeto es chico. Alcanza con quedarse con la componente conexa del máximo** (2026-12-15)
En la población completa de fastMRI (394 cortes, R = 2, c = 24), la máscara de §6.3 (τ = 0,05, d = 8) da una mediana de NRMSE de 3,0 %, pero colas de hasta 40 % y g p99 de hasta 8,4. Todos esos casos son de un solo estudio, `AXFLAIR_201_6002979`, cortes 9 y 11 a 15. Los fantasmas en PE del FLAIR, en la RSS de baja resolución, llegan al 16 % del máximo cuando el objeto es chico (el máximo baja). Quedan dentro de la máscara como islas separadas del objeto, y donde caen a medio FOV de él, SENSE intenta separar objeto de fantasma.
- Subir τ a 0,10 los saca, pero corta bordes oscuros del objeto en 17 cortes.
- Bajar τ a 0,02 no corta nada, pero los fantasmas se pegan al objeto.
- Quedarse con la componente conexa que contiene el máximo los saca sin tocar τ. Con d = 16: g p99 peor 2,51, NRMSE peor 11,4 % (ruido de los cortes de arriba, con g = 1), y 4 cortes con corte, a lo sumo 0,08 % de la energía.

*Cómo se vio:* cortes ordenados por NRMSE y por g; la RSS de baja resolución con los contornos de τ = 0,05 y 0,10 y el perfil por columna; un segundo barrido con y sin la componente del máximo. A resolución completa el objeto es una sola pieza en los 394 cortes. *Consecuencia:* propuesta de regla nueva ($\tau = 0{,}05$, componente del máximo, $d = 16$), ⏳ que la apruebe Julián. *Detalle:* [teoria_sense §6.6](teoria_sense.md).

**H31. La parte imaginaria del MAC llega a 2^34: el acumulador necesita 36 bits, no 35** (2026-11-16)
En un producto complejo de 16 × 16 bits, ur·ai + ui·ar vale +2^31 exacto cuando las cuatro son −2^15; la parte real no pasa de 2^31 − 2^15. Con 8 bobinas, P_im llega a 2^34. La "cota refinada" de 35 bits (§4.9, 2026-10-21) solo valía para la parte real. Se vio recorriendo las 16 combinaciones de extremos en NumPy, al preparar los anchos de D2.
*Consecuencia:* P de 36 bits a la entrada del redondeo (en el DSP48E2 sobra: acumula en 48). *Detalle:* [04 §4.9 y §4.13](04_precision.md).

**H33. El corner-turn in situ es una permutación de bits de la dirección, y con dos carriles alcanza con dos bancos por paridad** (2026-11-19)
Para transponer una bobina de 512 × 1024 en el mismo buffer en el que se lee la anterior, la dirección de cada trama es una permutación de los 19 bits del contador: con un carril, una rotación de 10 bits por trama (período 19); con dos carriles por pasada, otra permutación de bits (período 34). Las dos direcciones de un ciclo difieren en un solo bit, así que la paridad de la dirección las manda siempre a bancos distintos: cada banco recibe una lectura (puerto A) y una escritura (puerto B, con *byte write enable*) por ciclo, que es lo que da la URAM. Se vio simulando en NumPy a tamaño real (21 tramas transpuestas bien, 0 conflictos de banco en 40 tramas).
*Consecuencia:* el corner-turn entra en las 64 URAM sin ping-pong y sin tráfico extra en la DDR. *Detalle:* [02](02_arquitectura.md), estrategia 1. *Ubicación (2026-12-05, `link_design` en Vivado 2024.2, sin sintetizar):* las 64 URAM288 del XCK26 están en una sola columna (X0Y0 … X0Y63), 16 por región de reloj (X2Y0 … X2Y3); cada región tiene además 24 RAMB36. Implementado como el módulo `corner_turn` ([diseno_fft2d.md](diseno_fft2d.md)).

**H37. El corner-turn in situ con disparo en la primera muestra de la última fila nunca lee y escribe la misma dirección en el mismo ciclo** (2026-12-05)
Margen de lectura sobre escritura (RAW) ≥ 512 ciclos y de escritura sobre lectura (WAR) = 1023 con K0 = 0; la coincidencia de dirección solo aparece con K0 = N1 − 1, y ahí vale que la URAM ejecuta el puerto A (lectura) antes que el B (UG573 v1.14, cap. 2). El generador de direcciones B (período 4) necesita K0 > 0 si N1 ≥ 4·N2 (peor caso x = 1, margen 2·N2 + K0 − N1/2). *Cómo se vio:* script `s6` del agente de la FFT 2D (flanco a flanco y en 86 casos ciclo a ciclo), y las guardas del RTL y del C++ de `corner_turn`. *Detalle:* [diseno_fft2d.md](diseno_fft2d.md) F3 y F4.

## Infraestructura y verificación

**H27. El vm no detecta twiddles de un ancho equivocado** (2026-10-17)
RTL y modelo leen el mismo archivo equivocado y coinciden; solo el gtest (contra la DFT) lo ve, con SQNR de ~2 dB.
*Detalle:* [08](08_trampas.md).

**H28. Dos errores de la infraestructura que daban PASS falsos** (2026-10-17 y 2026-10-20)
`make` no recompilaba al cambiar los defines del JSON (se probaba la configuración anterior sin aviso), y `run_gtest` daba PASS cuando los tests quedaban *skipped* por una excepción. Los dos corregidos.
*Detalle:* [08](08_trampas.md).

**H29. GCC para aarch64 usa FMA por default, y eso rompe el bit a bit del código del PS** (2026-11-15)
Con `-O2`, `aarch64-none-elf-g++` (GCC 13.3, Vitis 2024.2) junta `a*b + c` en `fmadd` aunque se compile con `-std=c++17`: 12 instrucciones FMA en `ps_sense.o`. El FMA redondea una sola vez, así que el resultado ya no es el de NumPy en el último bit. Se vio contando instrucciones con `objdump`, y con un chequeo en tiempo de ejecución (a·a − (1 + 2⁻²⁹) con a = 1 + 2⁻³⁰ da 2⁻⁶⁰ con FMA y 0 sin FMA).
*Consecuencia:* el código del PS se compila con `-ffp-contract=off` (y nunca con `-ffast-math`), y `build_buffer` se niega a correr si detecta contracción. Con eso, U'' sale idéntico bit a bit a `unfold_ref.py` en la PC y en el A53 (qemu). *Detalle:* [05 §5.8](05_verificacion.md), [08](08_trampas.md).

**H32. Los estudios del fantoma ya no reproducen sus tablas: heredan `ROUND_CONV = 1`** (2026-11-17)
`fft2d_mask_study.py` arma la `fft2d` con `CORE`, que no fija `ROUND_CONV`, así que desde que el default pasó a 1 (2026-11-15) `fft2d_mask_study`, `mac_unfold_study` y `mac_output_study` corren con redondeo convergente, y sus tablas de §4.8–4.11 son *half-up*. Se vio al verificar el parche de D2: `mac_output_study.py` daba 52,01 dB en vez de 51,96 (m̂ complejo 51,12 en vez de 51,03), igual antes y después del parche; con `ROUND_CONV = 0` inyectado en `CORE` reproduce la tabla de §4.11 exacta. Los otros dos no se corrieron: que hereden el modo sale de leer el código (importan `Chain` de `fft2d_mask_study`). Los estudios de redondeo (`fft_rounding_study`, `fft2d_roundtrip_study`) sí fijan *half-up*.
*Consecuencia:* las diferencias son chicas (+0,05 a +0,09 dB) y no cambian ninguna decisión, pero un estudio corrido hoy no coincide con la bitácora. Decisión de Julián (2026-11-18): rehacer las tablas de §4.8–4.11 con convergente ([estado](estado.md)). **Hecho el 2026-11-29:** con `ROUND_CONV = 0` los tres estudios reproducen exacto las tablas viejas, y con convergente las conclusiones no cambian (801 / 384 da 51,12 dB, NB_U = 16, W = 24, n = 12 y G = 5, μ = 10⁻⁴); las tablas de §4.8–4.11 quedan en convergente con el *half-up* entre paréntesis. *Detalle:* [04 §4.11](04_precision.md).

