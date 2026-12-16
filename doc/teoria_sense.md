# Teoría de SENSE y del cálculo de U

*Parte de la bitácora de la tesis. Índice general: [bitacora.md](bitacora.md). Números y verificaciones: [04_precision.md](04_precision.md) §4.9–4.11; glosario de símbolos: [01_contexto.md](01_contexto.md). Las ecuaciones están en LaTeX: se ven con la vista previa de Markdown (`Ctrl+Shift+V`).*

**Trazabilidad.** Formulación de K. P. Pruessmann et al., *SENSE: Sensitivity Encoding for Fast MRI*, 1999 (⏳ no está en `books/`: en `books/papers/mri/` hay otro paper, *Cardiac Real-Time Imaging Using SENSE*), escrita con **nuestros** símbolos (glosario). Cuando haga falta la notación exacta del paper, se toma de una captura del paper, no de memoria. Las identidades están verificadas en NumPy (se indica dónde).

---

## 1. De dónde sale la imagen

En MRI cartesiano, lo que mide cada bobina no es la imagen sino su **transformada de Fourier 2D**, el *k-space*. Una fila del k-space se mide de una vez (dirección de *readout*, 1024 muestras); para medir otra fila hay que repetir la excitación con otro gradiente de fase (*phase-encode*). Por eso **el tiempo de adquisición es proporcional a la cantidad de filas de phase-encode**.

La bobina $l$ no ve la imagen $m$ tal cual, sino pesada por su **mapa de sensibilidad** $s_l$ (cuánto "ve" esa bobina de cada píxel; es suave, y alto cerca de la bobina):

$$
K_l = \mathcal{F}_{2D}\{\, s_l \cdot m \,\} + \text{ruido},
\qquad l = 0, \dots, L - 1, \quad L = 8
$$

y con todas las filas se recupera $s_l \cdot m = \mathcal{F}_{2D}^{-1}\{K_l\}$.

## 2. Acelerar: medir menos filas y aparece el plegado

Para ir más rápido se mide **una de cada $A_f$ filas** de phase-encode ($A_f = 2$: la mitad del tiempo). Medir en el k-space con paso $A_f$ equivale a reducir el campo de visión (FOV) por $A_f$ en esa dirección, y la IFFT de lo medido da una imagen **plegada**: cada píxel es la suma de $A_f$ píxeles verdaderos separados $N / A_f$ filas.

$$
y_l(x, p) = \sum_{a=0}^{A_f - 1} s_l\!\left(x,\; p + a\,\tfrac{N}{A_f}\right)\, m\!\left(x,\; p + a\,\tfrac{N}{A_f}\right),
\qquad p = 0, \dots, \tfrac{N}{A_f} - 1
$$

Con $A_f = 2$ y $N = 1024$: el píxel plegado $(x, p)$ mezcla las filas $p$ y $p + 512$. La imagen plegada de cada bobina es de 512 × 1024; esto es lo que calcula la IFFT 2D del FPGA.

**Verificado (NumPy):** la IFFT 2D de un k-space al que se le saca una fila de cada dos da exactamente la suma de las dos mitades de la imagen, sin factor $1/A_f$ con la normalización de `ifft2` sobre el tamaño submuestreado (§3.8, check A).

## 3. SENSE: separar lo superpuesto con las bobinas

En un mismo píxel plegado, cada bobina ve **la misma mezcla con distintos pesos**, porque cada una tiene su mapa. Juntando las $L$ bobinas, para cada $(x, p)$:

$$
\mathbf{y} = S\,\mathbf{m},
\qquad
\mathbf{y} \in \mathbb{C}^{L},\;\;
\mathbf{m} \in \mathbb{C}^{A_f},\;\;
S \in \mathbb{C}^{L \times A_f},
\qquad
S[l, a] = s_l\!\left(x,\; p + a\,\tfrac{N}{A_f}\right)
$$

- $\mathbf{y}$: las 8 imágenes plegadas en ese píxel.
- $\mathbf{m}$: los 2 píxeles verdaderos que se superponen ahí.

Son 8 ecuaciones con 2 incógnitas: sobra información, y se resuelve por **mínimos cuadrados**:

$$
\hat{\mathbf{m}} = \left(S^{\mathsf{H}} S\right)^{-1} S^{\mathsf{H}}\, \mathbf{y} = U\,\mathbf{y},
\qquad U \in \mathbb{C}^{A_f \times L} \quad \text{(la "matriz de desplegado")}
$$

$U S = I$: si no hubiera ruido, $\hat{\mathbf{m}} = \mathbf{m}$ exacto. **Verificado:** $\lVert U S - I \rVert \approx 4\cdot10^{-16}$ y $\lVert U\mathbf{y} - \mathbf{m} \rVert \approx 5\cdot10^{-16}$ con $S$ al azar (NumPy).

Pruessmann incluye además la covarianza del ruido entre bobinas, $\Psi$:

$$
U = \left(S^{\mathsf{H}} \Psi^{-1} S\right)^{-1} S^{\mathsf{H}} \Psi^{-1}
$$

Nosotros usamos $\Psi = I$ (bobinas con ruido independiente e igual), que es el caso más simple; ⏳ revisarlo con datos reales.

**El costo de acelerar:** cuanto más parecidas son las filas de $S$ (bobinas que ven parecido a los dos píxeles superpuestos), peor condicionada está $S^{\mathsf{H}}S$ y más se amplifica el ruido. Pruessmann lo mide con el **factor g** (*g-factor*) por píxel. La SNR de la imagen SENSE, comparada con la de una adquisición completa, pierde dos cosas: $\sqrt{A_f}$ porque se midieron $A_f$ veces menos filas, y $g$ por la geometría de las bobinas:

$$
\mathrm{SNR}_{\text{SENSE}} = \frac{\mathrm{SNR}_{\text{full}}}{g\,\sqrt{A_f}},
\qquad
g_\rho = \sqrt{\left[\left(S^{\mathsf{H}} \Psi^{-1} S\right)^{-1}\right]_{\rho\rho}\,\left[S^{\mathsf{H}} \Psi^{-1} S\right]_{\rho\rho}} \;\ge\; 1
$$

donde $\rho$ es cada uno de los $A_f$ píxeles verdaderos de la posición plegada. Fuentes: Brown, Cheng y Haacke, ec. 28.46–28.47 (usan $B$ por $S$ y $R$ por $A_f$), y Weiger, Pruessmann y Boesiger 2000 (`books/papers/mri/`).

- Con $\Psi = I$, $g$ sale de lo que **ya calcula el PS**: $A = S^{\mathsf{H}}S$ y su inversa (la diagonal de $A^{-1}$ es la varianza del ruido de $\hat{\mathbf{m}}$, porque $U U^{\mathsf{H}} = A^{-1}$). **Verificado (NumPy, 2026-11-16):** $g \ge 1$ y $\operatorname{diag}(U U^{\mathsf{H}}) = \operatorname{diag}\big((S^{\mathsf{H}}S)^{-1}\big)$ en 2000 casos al azar ($L = 8$, $A_f = 2$).
- ⏳ Con $\lambda > 0$ la covarianza de $\hat{\mathbf{m}}$ pasa a ser $U_\lambda U_\lambda^{\mathsf{H}}$, que ya no es $(S^{\mathsf{H}}S + \lambda I)^{-1}$: hay que verificar en NumPy qué $g$ usar antes de usarlo para elegir $\lambda$.

## 4. Regularización (Tikhonov)

Donde los mapas se anulan (afuera del objeto, o mapas tipo ESPIRiT enmascarados), $S^{\mathsf{H}}S$ es singular y no se puede invertir. Se regulariza:

$$
U_\lambda = \left(S^{\mathsf{H}} S + \lambda I\right)^{-1} S^{\mathsf{H}},
\qquad\text{y entonces}\qquad
U_\lambda S = I - \lambda \left(S^{\mathsf{H}} S + \lambda I\right)^{-1}
$$

El sesgo relativo es del orden de $\lambda / d_{\min}$ (el pivote más chico). **Verificado** a $10^{-15}$ (§4.10). Con mapas enmascarados y sin regularizar, el cálculo falla en el 83 % de las posiciones; con

$$
\lambda = 10^{-4} \cdot \operatorname{mediana}\!\left(\operatorname{diag} S^{\mathsf{H}}S\right)
$$

no hay divisiones por cero en ningún caso y la imagen pierde 0,02 dB respecto de $\lambda = 10^{-6}$ (§4.10). Con datos reales $\lambda$ también va a regular el ruido amplificado (factor g): ⏳ elegirlo con fastMRI.

## 5. Por qué U se calcula en el PS y una sola vez

**Los mapas no cambian entre tramas** (la bobina y el paciente están quietos), así que $U$ tampoco. Toda la parte cara y delicada (formar $S^{\mathsf{H}}S$, invertir, dividir) se hace **una vez por sesión en el PS** (el ARM A53, en punto flotante), y en cada trama la PL solo hace la IFFT 2D y un **producto matriz-vector** de 2 × 8 por píxel plegado. No hay divisiones ni raíces en tiempo real.

### 5.1 El algoritmo en el PS: LDLᴴ sin raíces

Por cada posición plegada $(x, p)$, con $S$ de 8 × 2:

1. Se arma la matriz de 2 × 2, hermitiana y definida positiva:

$$
A = S^{\mathsf{H}} S + \lambda I
$$

2. Se factoriza $A = \mathcal{L}\, D\, \mathcal{L}^{\mathsf{H}}$ ($\mathcal{L}$ triangular inferior con unos en la diagonal, $D$ diagonal), columna por columna:

$$
d_j = A_{jj} - \sum_{k<j} \left|\mathcal{L}_{jk}\right|^2 d_k,
\qquad
\mathcal{L}_{ij} = \frac{A_{ij} - \sum_{k<j} \mathcal{L}_{ik}\, d_k\, \overline{\mathcal{L}_{jk}}}{d_j}
\quad (i > j)
$$

   $A$ es definida positiva **si y solo si todos los $d_j > 0$**: es el chequeo de validez de cada posición.

3. $U = A^{-1} S^{\mathsf{H}}$, resolviendo para cada bobina $l$:

$$
\mathcal{L}\,\mathbf{z} = \overline{S[l, :]}^{\,\mathsf{T}},
\qquad
\mathbf{w} = D^{-1} \mathbf{z},
\qquad
\mathcal{L}^{\mathsf{H}}\, \mathbf{u}_l = \mathbf{w}
$$

Por qué $\mathcal{L} D \mathcal{L}^{\mathsf{H}}$ y no Cholesky: **no necesita raíces cuadradas**, y para $A_f = 2$ cuesta 328 flops, 2 divisiones y 32 redondeos por posición (**172 Mflop por sesión**; ⏳ medir en el A53, se estima menos de un segundo). Sirve igual para $A_f$ = 3 y 4. (En la bitácora el factor triangular se escribe $L$; acá $\mathcal{L}$ para no confundirlo con la cantidad de bobinas.)

**Verificado (§4.10):** $\mathcal{L} D \mathcal{L}^{\mathsf{H}} = A$ y $U$ = `np.linalg.solve` con error relativo $10^{-15}$ a $10^{-16}$, para $A_f$ = 2, 3 y 4, con y sin $\lambda$. Referencia del código del PS: `model/unfold_ref.py` (re e im separados y en el orden de operaciones del futuro C, para poder exigirle al C bit a bit).

### 5.2 De U a lo que lee la PL (U'')

La PL no recibe $U$ tal cual. El PS le mete adentro tres constantes, para que la PL solo multiplique y sume:

$$
U' = \frac{U}{g_l},
\qquad
U'' = U' \cdot \frac{2^{-E}}{K_c}
$$

- $g_l$: la ganancia con la que se normalizó el k-space de la bobina $l$ (su pico a 0,9 del fondo de escala de 16 bits).
- $E$: un exponente común por sesión, para que $U''$ entre en 16 bits.
- $K_c$: la ganancia del CORDIC ([teoria_cordic.md](teoria_cordic.md)).

En cada píxel plegado y para cada uno de los 2 píxeles verdaderos, la imagen es:

$$
\hat{m}\big(x,\; p + 512\,a\big) = 2^{\,S_1 + S_2 - 19} \sum_{l} U'(x, p, a, l)\; A_l(x, p)
$$

donde $A_l$ es la salida de la IFFT 2D (en Q1.15) y la potencia de 2 deshace el escalado de la FFT (§4.9). Lo que **calcula la PL** es la misma suma, pero con $U''$, que trae adentro $2^{-E}$ y $1/K_c$:

$$
\frac{\hat{m}\big(x,\; p + 512\,a\big)}{K_c} = 2^{\,S_1 + S_2 - 19 + E} \sum_{l} U''(x, p, a, l)\; A_l(x, p)
$$

El $1/K_c$ no se corrige: el CORDIC calcula la magnitud multiplicando por su ganancia $K_c$, así que a la salida queda $|\hat{m}|$ en la escala correcta ($\approx |\hat{m}| \cdot 2^{F_{\text{OUT}}}$, con el corrimiento $D = 49 - S - E - F_{\text{OUT}}$ de §4.11). **Verificado (NumPy, `mac_cordic_fxp.py`, 2026-11-16):** el lado derecho difiere de $\hat{m}$ en un 39 % ($1 - 1/K_{12}$) y de $\hat{m}/K_{12}$ en $3\cdot10^{-5}$ (la cuantización de $U''$; $5\cdot10^{-5}$ con otra semilla en la PC con WSL2); a la salida del CORDIC, el error contra $|\hat{m}|\cdot 2^{F_{\text{OUT}}}$ tiene media $+0{,}01$ LSB (la escala es la correcta). *(Corrección del 2026-11-16: antes este párrafo decía que la PL calcula $\hat{m}$, sin el $1/K_c$.)* $U''$ son 2 × 8 coeficientes complejos de 16 + 16 bits por posición: **32 MiB** en DDR, guardados en el mismo orden bit-reversed en que sale la IFFT 2D (así el MAC no reordena nada).

## 6. Los mapas de sensibilidad

Hasta el 2026-12-13 usamos mapas **sintéticos** (`model/gen/gen_smaps.py`). Con datos reales hay que estimarlos, una vez por sesión. Por ahora en la PC (decisión de Julián del 2026-12-05, opción A); en el A53, más adelante.

### 6.1 Qué es un mapa y por qué alcanza uno relativo

La imagen de la bobina l es el objeto multiplicado por la sensibilidad de esa bobina, más ruido:

$$
I_l(\mathbf{r}) = C_l(\mathbf{r})\, m(\mathbf{r}) + n_l(\mathbf{r})
$$

SENSE no necesita $C_l$ en unidades absolutas: si todos los mapas se multiplican por la misma función $h(\mathbf{r})$ (compleja), la reconstrucción da $m/h$. Lo que importa es la relación **entre** bobinas en cada píxel. Como el hardware entrega $|\hat{m}|$ (CORDIC), la fase de $h$ desaparece y queda solo su módulo, que define "en qué escala" sale la imagen.

### 6.2 RSS del centro del k-space

1. Del k-space **completo** (un *pre-scan* de calibración; en fastMRI, el centro del dato completo) se toma un bloque central de $c_{\text{PE}} \times c_{\text{RO}}$ muestras con ventana de Hann, se rellena con ceros a 1024 × 1024 y se hace la IFFT 2D. Salen imágenes de baja resolución $I_l^{\text{low}}$, sin plegado.
2. Se normaliza por la raíz de la suma de cuadrados:

$$
s_l(\mathbf{r}) = \frac{I_l^{\text{low}}(\mathbf{r})}{\sqrt{\sum_{l'} \left| I_{l'}^{\text{low}}(\mathbf{r}) \right|^2}}
$$

- **El objeto se cancela en el cociente:** $I_l^{\text{low}} \approx C_l\, m^{\text{low}}$ porque $C_l$ es suave, así que $s_l \approx C_l\, e^{j\varphi_m} / \lVert C \rVert$. Es el mapa verdadero dividido por $h = \lVert C \rVert\, e^{-j\varphi_m}$ (§6.1). La fase del objeto queda adentro del mapa y se va con la magnitud.
- **Escala de la imagen:** con estos mapas, $\sum_l |s_l|^2 = 1$ en cada píxel, y SENSE sin acelerar da $\sum_l s_l^* I_l$, que es la RSS de las imágenes si los mapas salen del mismo dato. Por eso la referencia natural es la RSS del k-space completo.
- **λ en unidades absolutas:** como la diagonal de $S^{\mathsf{H}}S$ vale 1 adentro de la máscara, "λ = 10⁻⁴ × mediana de diag(SᴴS)" es λ = 10⁻⁴ (la mediana tomada adentro de la máscara).
- La ventana de Hann evita el *ringing* (Gibbs) del recorte del k-space. $c_{\text{RO}} = 2\,c_{\text{PE}}$ porque el FOV de RO de fastMRI está sobremuestreado × 2: así la resolución física es la misma en los dos ejes.
- *(Corrección del 2026-12-13: antes acá decía que "la división se va al infinito afuera del objeto". No: $|s|$ vale 1 en todos lados. Afuera del objeto $s_l$ es ruido dividido por su propia norma, un vector unitario sin sentido físico, y el problema es ese.)*

### 6.3 La máscara

Afuera del objeto, $s_l$ es un vector de norma 1 que no dice nada de la bobina. SENSE lo toma en serio: para un píxel del objeto cuyo compañero plegado cae en el aire, resuelve dos incógnitas en vez de una, y si los dos vectores de mapa se parecen, la matriz queda mal condicionada.

- **Con máscara**, $s_l = 0$ afuera. Para ese píxel, $S$ tiene una columna nula y con λ > 0 el compañero sale 0: queda una sola incógnita y g = 1.
- **Máscara:** RSS de baja resolución > τ · máximo, rellenando los huecos, y dilatada d píxeles. La regla es **no cortar objeto**: un píxel del objeto con mapa 0 no se reconstruye, y su señal se va al compañero.
- **No dilatar de más:** el borde agregado es aire con mapas sin sentido, y vuelve a aparecer el problema de arriba.

### 6.4 Grilla del hardware

La IFFT 2D sin *shifts* sobre el k-space centrado de fastMRI entrega, para cada bobina,

$$
y_{hw}[x, p] = \frac{1}{1024}\, (-1)^{x + p}\, \Big( \tilde{I}[x, p] + \tilde{I}[x, p + 512] \Big),
\qquad \tilde{I} = \operatorname{ifftshift}(I)
$$

Por eso los mapas van como $S_{hw} = \operatorname{ifftshift}(S)$, en los dos ejes. Si el PS estima los mapas con la misma IDFT sin *shifts*, salen $(-1)^{x+y}\,\operatorname{ifftshift}(S)$: el signo es el mismo para las 8 bobinas y para las dos réplicas (p y p + 512 tienen la misma paridad), así que la magnitud de la imagen no cambia.

### 6.5 Resultados con fastMRI (2026-12-13, NumPy, 4 cortes)

Estudio `smaps_study.py` y `smaps_regions.py` (scratchpad; copia en `~/mri-fpga-wip/smaps/`). Preprocesamiento de `fastmri_prep.py`: blanqueo, 8 virtuales y relleno a 1024 × 1024. Después: líneas pares de PE, IFFT sin *shifts* (la del hardware), U por LDLᴴ con `unfold_ref.py` y la imagen de vuelta a la grilla centrada. Todo en `double`, sin cuantizar: mide los mapas, no el hardware.

Cortes: `AXT2_209` (3 T), `AXFLAIR_200` (3 T), `AXT1POST_205` (1,5 T) y `AXT1_202` (1,5 T, 272 líneas de PE). El objeto ocupa el 61–74 % del FOV en PE, así que con R = 2 entre el 16 y el 43 % del objeto se pliega sobre objeto ("solape"); el resto, sobre aire.

| Mapas | NRMSE contra la RSS completa | g medio | g p99 | g máx. | g en el solape |
|---|---|---|---|---|---|
| Del dato completo (crimen inverso, control) | 0,00 % | — | — | — | — |
| RSS, c = 24, **sin máscara** | 4,4–9,3 % | 1,37–1,72 | 4,0–4,9 | 5,4–6,7 | 1,02–1,06 |
| RSS, c = 24, **τ = 0,05, d = 8** | **2,2–5,2 %** | **1,01–1,02** | 1,06–1,17 | 1,15–1,71 | 1,02–1,06 |
| ídem, d = 16 | 2,2–5,2 % | 1,01–1,03 | 1,10–1,38 | 1,42–2,72 | igual |
| ídem, τ = 0,20, d = 0 (ajustada) | 2,2–5,7 % | ≈ 1 | — | — | igual; en `AXT2_209` corta 1,2 % del objeto y el NRMSE sube de 3,6 a 4,4 % |
| c = 16 / 32 / 48 (τ = 0,05, d = 8) | c = 16: +0,1 a +0,2 puntos respecto de c = 24; c = 32 y 48: −0,03 a −0,1 | — | — | — | — |

- **Grilla (§6.4), verificado:** residuo relativo 3–4·10⁻¹⁶ en los 4 cortes, c = 1/1024 exacto. Con los mapas del dato completo, en la grilla del hardware con ifftshift, la reconstrucción coincide con la RSS (NRMSE 0,00 %). Los mapas estimados con la IDFT sin *shifts* son $(-1)^{x+y}\,\operatorname{ifftshift}(S)$ exactamente (diferencia 0,0) y dan la misma imagen. Esto cierra el ⚠ de [diseno_fft2d](diseno_fft2d.md) F5, punto 1.
- **Sin máscara es malo:** g llega a 5–7 justo donde no debería haber nada que desplegar (objeto sobre aire). En el solape g es 1,02–1,06 igual: 8 bobinas virtuales separan bien dos réplicas a medio FOV de distancia.
- **Con máscara**, g ≈ 1 casi en todo el objeto. De 0 a 8 píxeles de dilatación da lo mismo; con 16, g máx. sube por el borde de aire.
- **λ:** 0 y 10⁻⁴ dan lo mismo sin máscara; con máscara hace falta λ > 0 (H25).
- **Lo que queda (2–5 %) no son los mapas: son fantasmas en PE del propio dato.**
  - En las filas de RO que cruzan el objeto, la RSS del aire vale 1,4–1,5 veces la de ruido puro; en las filas sin objeto, 1,0. Es señal que el movimiento y el flujo reparten a lo largo de PE.
  - Con R = 2 y máscara, lo que hay en el aire a medio FOV se suma sobre el objeto: 2,5–5,6 % de la norma del objeto, contra 1,4–2,6 % si fuera solo ruido.
  - La referencia (RSS del dato completo) deja esos fantasmas en el aire; SENSE con máscara los pone encima del objeto.
  - El ruido solo explica 1,2–2,5 % (con g ≈ 1, es el √2 de medir la mitad).
- **ESPIRiT:** no lo probé (`sigpy` no está en el venv). Con R = 2, FOV completo y g ≈ 1, le queda poco para mejorar: a lo sumo, el error de los mapas en el solape, que no separé del resto. Su otra ventaja es la máscara automática, por autovalores. Queda como comparación opcional.
- ⏳ **Pendiente:**
  - ~~elegir τ, d y c con la población completa (394 cortes), no con 4~~ → hecho en §6.6 (⏳ que Julián apruebe la regla);
  - medir el costo en el A53 (estimación inicial: ~79 Mflop, decenas de ms);
  - un caso con movimiento entre la calibración y las tramas (la máscara dilatada da margen; no está medido).

### 6.6 Población completa (2026-12-15, NumPy, 394 cortes)

Dos estudios, con el mismo flujo de §6.5 (todo en `double`, la grilla del hardware, SENSE con $R = 2$ y $\lambda = 10^{-4}$ en forma cerrada, verificada contra `unfold_ref.py` con un residuo de $10^{-15}$):

- `smaps_population_study.py`: todas las combinaciones de $c \in \{16, 24, 32\}$, $\tau \in \{0{,}02;\ 0{,}05;\ 0{,}10\}$ y $d \in \{0, 4, 8, 16\}$, más la variante sin máscara (4075 s con 3 procesos);
- `smaps_components_study.py`: $c = 24$, con y sin quedarse con la componente conexa que contiene el máximo de la RSS de baja resolución (1489 s).

Scripts, CSV y la figura de los casos raros en `~/mri-fpga-wip/smaps/` (fuera del repo, por el DUA de fastMRI).

**El objeto de evaluación** es la RSS completa suavizada ($\sigma = 4$ px) por encima del aire (media más 8 desvíos) y del 5 % del máximo, con los huecos rellenos. A resolución completa es **una sola pieza en los 394 cortes** (contando las componentes de más del 1 % de la mayor).

**Métricas nuevas:**

- *corte*: fracción de los píxeles del objeto que quedan afuera de la máscara. Ahí el mapa vale cero, así que el píxel sale negro y lo que tenía se pliega sobre su compañero;
- *energía cortada*: la misma fracción, pesada con el cuadrado de la RSS.

Todas las filas son con $c = 24$. NRMSE en %, contra la RSS completa, adentro del objeto.

| Máscara | Cortes con corte | Corte máx. (píxeles / energía) | NRMSE mediana / p95 / máx. | g p99: mediana / p95 / máx. | g máx.: mediana / máx. |
|---|---|---|---|---|---|
| Sin máscara | — | — | 5,24 / 13,50 / 47,86 | 3,32 / 7,79 / 12,88 | 4,23 / 18,45 |
| τ = 0,05, d = 8 (la de §6.5) | 15 | 0,70 % / 0,31 % | 3,01 / 7,62 / 39,90 | 1,07 / 1,23 / 8,43 | 1,15 / 10,77 |
| τ = 0,05, d = 16 | 3 | 0,25 % / 0,08 % | 3,02 / 7,65 / 44,02 | 1,10 / 1,54 / 8,49 | 1,39 / 10,77 |
| τ = 0,02, d = 16 | 0 | — | 3,11 / 8,71 / 47,86 | 1,36 / 4,55 / 10,16 | 2,40 / 17,47 |
| τ = 0,10, d = 16 | 17 | 1,48 % / 0,92 % | 3,02 / 7,61 / 11,44 | 1,07 / 1,18 / 1,40 | 1,13 / 3,37 |
| **τ = 0,05, componente del máximo, d = 16 (propuesta)** | **4** | **0,31 % / 0,08 %** | **3,02 / 7,38 / 11,44** | **1,10 / 1,40 / 2,51** | **1,38 / 6,22** |
| τ = 0,05, componente del máximo, d = 8 | 15 | 2,18 % / 0,31 % | 3,01 / 7,38 / 11,44 | 1,07 / 1,21 / 2,03 | 1,15 / 6,01 |
| τ = 0,02, componente del máximo, d = 16 | 0 | — | 3,07 / 7,81 / 47,86 | 1,33 / 3,72 / 8,43 | 2,28 / 14,35 |

**Qué se ve:**

- **La mediana no se mueve** (3,0 %, contra 5,2 % sin máscara): lo de §6.5 vale para la población. Lo que cambia entre las variantes son las colas.
- **Los peores casos son un solo estudio, `AXFLAIR_201_6002979`, cortes 9 y 11 a 15** (H43). Es un FLAIR con fantasmas en PE fuertes. En los cortes de arriba el objeto es chico (1–15 % del FOV), así que el máximo baja y los fantasmas, en la imagen de baja resolución, pasan el 5 % del máximo: en el corte 15 llegan al 16 %. La máscara se los queda, y donde caen a medio FOV del objeto SENSE intenta separar objeto de fantasma: g de 7 a 11 y NRMSE de hasta el 40 %. Sin esos cortes, τ = 0,05 y d = 8 tendrían colas como las de la propuesta.
- **Los cortes con corte son de dos estudios T1 pre-contraste** (`AXT1PRE_200_6002079` y `AXT1PRE_210_6001675`): bordes del objeto oscuros (señal baja en el cuero cabelludo y una muesca en la línea media) que en baja resolución quedan bajo el 5 %. Es poca energía: como máximo 0,31 % con d = 8 y 0,08 % con d = 16.
- **τ = 0,02** no corta nada, pero agranda la máscara hasta tocar las bandas de fantasmas en más estudios: g p95 de 4 a 5.
- **τ = 0,10** limpia los fantasmas pero corta 17 cortes, hasta el 0,92 % de la energía.
- **La componente del máximo** saca las islas de fantasmas sin subir τ: el objeto es una sola pieza a resolución completa, y la componente que contiene el máximo de la RSS de baja resolución es siempre la del objeto. La máscara a τ = 0,05 tiene más de una componente en 9 de 394 cortes (con τ = 0,10, en 3). En uno solo de ellos (`AXT1PRE_200_6002079`, corte 15) la segunda componente era un pedazo oscuro del objeto, despegado a baja resolución: con d = 8 se pierde el 2,18 % de los píxeles (0,29 % de la energía); con d = 16 la dilatación lo recupera casi entero (0,31 % y 0,01 %).
- **Los NRMSE de 9 a 11 % que quedan** son los cortes de más arriba (el 15 de cada estudio, el objeto en el 0,1–2 % del FOV), con g = 1,00: es ruido, no SENSE. Con R = 1 y los mismos mapas ya dan 5–6,5 %.
- **c:** con τ = 0,05, c = 16 empeora la mediana 0,2 puntos (3,22–3,23 %) y c = 32 la mejora 0,05 (2,96–2,97 %) pero corta más cortes (6 y 15, según d). Se queda **c = 24**.

**Propuesta (⏳ Julián):** la regla de la máscara pasa a ser

$$
M = \operatorname{dil}_d\Big(\operatorname{comp}_{\max}\big(\operatorname{fill}(\mathrm{RSS}_{\text{baja}} > \tau \cdot \max \mathrm{RSS}_{\text{baja}})\big)\Big)
$$

con $\tau = 0{,}05$, $d = 16$ y $c = 24$. En palabras: umbral al 5 % del máximo de la RSS de baja resolución, huecos rellenos, **la componente conexa que contiene el máximo**, y dilatada 16 píxeles. Contra la de §6.5: el g p99 peor pasa de 8,43 a 2,51, el NRMSE peor de 39,9 a 11,4 %, y los cortes con corte de 15 a 4 (energía cortada máxima de 0,31 a 0,08 %).

**No verificado:**

- que un objeto de verdad partido en dos (otra anatomía, dos piernas) funcione con la componente del máximo: con cerebro no pasa. Para otro caso habría que quedarse con las componentes de más de una fracción del máximo, no con una sola;
- ESPIRiT, que arma la máscara por autovalores y no tendría este problema (sigue sin probar, §6.5);
- el costo de `label` en el A53, si algún día los mapas pasan al PS (en la PC es despreciable).

## 7. Nuestros números

| | Valor |
|---|---|
| Imagen final | 1024 × 1024 |
| Bobinas, aceleración | $L = 8$, $A_f = 2$ (en phase-encode) |
| k-space por bobina | 512 filas de phase-encode × 1024 de readout |
| Imagen plegada por bobina | 512 × 1024 |
| Posiciones plegadas | 524 288 (cada una con un $U$ de 2 × 8) |
| MAC por trama | 1024 × 512 × 16 = 8,39 M productos complejos |
| $U''$ | 32 MiB por sesión, leído entero en cada trama (32 MiB × 20 fps = 640 MiB/s = 671 MB/s) |
| $\lambda$ | $10^{-4}$ × mediana de $\operatorname{diag}(S^{\mathsf{H}}S)$ (propuesta, a confirmar con fastMRI) |

## Referencias

- K. P. Pruessmann, M. Weiger, M. B. Scheidegger, P. Boesiger, *SENSE: Sensitivity Encoding for Fast MRI*, MRM 1999 (⏳ no está en `books/`).
- M. Weiger, K. P. Pruessmann, P. Boesiger, *Cardiac Real-Time Imaging Using SENSE*, MRM 43:177–184, 2000 (`books/papers/mri/`): la fórmula de SNR con $g$ y $\sqrt{R}$.
- R. W. Brown, Y.-C. N. Cheng, E. M. Haacke et al., *Magnetic Resonance Imaging: Physical Principles and Sequence Design*, 2.ª ed., cap. 28, §28.4, ec. 28.42–28.47 (`books/`).
- Akçakaya et al., *Magnetic Resonance Image Reconstruction: Theory, Methods and Applications*; *Parallel Imaging in Clinical MR Applications*; Paul y Mathew, *Regularized Image Reconstruction in Parallel MRI with MATLAB*; Liang y Lauterbur, *Principles of MRI: A Signal Processing Perspective* (`books/`).
- Watkins, *Fundamentals of Matrix Computations*; Golub y Van Loan, *Matrix Computations*: factorización LDLᴴ (`books/`).
