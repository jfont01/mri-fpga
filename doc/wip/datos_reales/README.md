# Datos reales (fastMRI): traspaso a la PC con WSL2 (2026-11-29)

*Parte de la bitácora. Plan, decisiones y primeros números: [datasets_reales.md](../../datasets_reales.md) §9.*

> **2026-12-05: los scripts ya están en `model/`** (`fastmri_io.py`, `fastmri_prep.py`, `fastmri_fetch.py`, `fastmri_view.py`, `noise_study.py`; ver [06 §6.4](../../06_infraestructura.md)). Los de `scripts/` de esta carpeta quedan como el prototipo histórico; para bajar datos usar `model/fastmri_fetch.py` (mismos argumentos, con nombres: `--min-coils 8 --max-gb 80 --quota T2=8,FLAIR=8,T1=9`).

## Qué hay acá

| Archivo | Qué hace |
|---|---|
| `scripts/fetch_fastmri_subset.py` | Lee un `.tar.xz` de fastMRI en *streaming* (de `curl` por stdin) y guarda solo los `.h5` que entran en los cupos por contraste y tienen ≥ `MIN_COILS` bobinas; corta cuando se llenan los cupos o cuando leyó `MAX_GB`. Escribe `manifest.csv` en la carpeta de salida y, si ya existe, saltea lo que ya está (se puede reanudar). |
| `scripts/tar_first_n.py` | Lo mismo, sin filtro: los primeros N `.h5`. |
| `scripts/inspect_fastmri.py` | Resumen de cada `.h5`: forma del k-space, header ISMRMRD (matriz, FOV, límites de PE, equipo, campo, bobinas) y rango de |k|. |
| `scripts/study_os_cc.py` | Corte del medio de un archivo: energía en la mitad central del RO, σ por bobina en LSB de Q1.15, opción (b) recortando el sobremuestreo, correlación de ruido, blanqueo + SVD a 8 y σ en LSB de las 8 virtuales. |
| `manifest_brain_val_parcial.csv` | Lo que se bajó en la PC con Ubuntu hasta las 21:31 del 2026-11-29 (la descarga seguía). |

Correr siempre con el venv del repo y `python3 -I` (los `.h5` bajados son datos no confiables; `-I` no carga módulos de la carpeta actual). `tarfile` extrae con el filtro `data` (no escribe fuera de la carpeta destino).

## Los links

Están en el mail de NYU del 2026-11-29 (vencen a los 90 días). **No van al repo** (llevan la firma de acceso y el repo es público). Guardarlos fuera del repo, por ejemplo `~/fastmri_links/brain_multicoil_val_batch_0.txt` (una línea con el link entre comillas sacadas), con `chmod 600`.

## Cómo bajar el mismo subconjunto en la PC con WSL2

Los datos van en `datasets/fastmri/` en la raíz del repo (está en el `.gitignore` desde `d91b596`). El archivo `.tar.xz` siempre trae los `.h5` en el mismo orden, así que con los mismos cupos sale **la misma selección** que en la PC con Ubuntu.

```bash
cd <raíz del repo>
source scripts/python/venv/bin/activate
mkdir -p datasets/fastmri/brain_multicoil_val
curl -s "$(cat ~/fastmri_links/brain_multicoil_val_batch_0.txt)" \
  | python3 -I doc/wip/datos_reales/scripts/fetch_fastmri_subset.py \
      datasets/fastmri/brain_multicoil_val 8 80 T2=8,FLAIR=8,T1=9
```

- Cupos: T2 = 8, FLAIR = 8, T1 (T1, T1PRE y T1POST) = 9; ≥ 8 bobinas; tope de 80 GiB leídos del stream.
- En la PC con Ubuntu, a ~18 MB/s, los 8 T2 y los primeros FLAIR y T1 salieron en los primeros ~11 GiB (9 min). Casi todos los que se descartan son de 4 bobinas (Avanto y TrioTim).
- Espacio: unos 15–20 GB para los 25 archivos.
- Alternativa: copiar `datasets/fastmri/` desde la PC con Ubuntu (disco externo o red).

## Lo que ya se midió (2 cortes, 3 T; datasets_reales §9)

- σ de la bobina virtual 1 (la que decide el ancho): **~8 LSB** de Q1.15 con el sobremuestreo del RO, ~6 LSB recortándolo. Si se confirma en los 25 archivos, **16 bits de entrada alcanzan**.
- 8 virtuales retienen el 97,5–97,8 % de la energía; la RSS con 8 difiere 0,5–0,6 % de la RSS con todas.
- Blanquear y hacer SENSE con Ψ = I es exactamente SENSE con la Ψ verdadera (verificado en NumPy, 500 casos).
- Los archivos FLAIR y T1 que salieron son de 640 de RO (no 768); los T2, de 768 × 396.

## Próximo paso

1. Estudio de ruido en los ~25 archivos: σ en LSB de las 8 virtuales, por corte, contraste, equipo y campo, con y sin sobremuestreo; distribución (no solo el promedio). Decide 16 o 18 bits (§4.4).
2. Máscaras 801 / 384 con datos reales (picos, saturación y margen, peor caso de la población) con el modelo bit a bit de la `fft2d`.
3. Cadena completa: mapas (RSS del centro y de referencia), barrido de λ, U'', factor g (pseudo-réplicas) y SNR contra la referencia.
