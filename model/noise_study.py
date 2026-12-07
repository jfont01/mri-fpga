#!/usr/bin/env python3
"""
noise_study.py -- ruido termico de fastMRI en LSB de la entrada del FPGA: decide 16 o 18 bits (sec. 4.4).

Para cada corte de cada archivo (fastmri_io.list_files: los del manifest), con la cadena de
fastmri_prep.prepare_frame (blanqueo, 8 virtuales, relleno a 1024 x 1024, Af = 2, pico de
cada virtual a 0,9 del fondo de escala):

    sigma_LSB(virtual l) = (1/sqrt2) * g_l * 2^15        (sigma por componente)
    perdida(nb)          = 10 log10(1 + 1 / (12 sigma^2)), con sigma en LSB de nb bits

en las dos variantes del sobremuestreo del RO: (a) mantenido (decision del 2026-11-29) y
(b) recortado (el caso conservador). Lo que decide es la virtual con sigma mas chico (la de
mas senal) del peor corte.

Salidas: un CSV por corte y un resumen por consola (por contraste y por campo).

Uso:
    python3 model/noise_study.py datasets/fastmri/brain_multicoil_val --csv <salida.csv> [--workers 6] [--max-files N]
"""
from __future__ import annotations

import os
# Un hilo de BLAS por proceso: con varios procesos y numpy multihilo la PC se satura
# (carga ~60 en 16 nucleos) y anda mas lento. Se fija antes de importar numpy.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import csv
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import fastmri_io as fio          # noqa: E402
import fastmri_prep as prep       # noqa: E402

N_VIRTUAL = 8


def group_of(acq: str) -> str:
    a = acq.upper()
    return "T2" if "T2" in a else "FLAIR" if "FLAIR" in a else "T1" if "T1" in a else a


def study_slice(task):
    path, s = task
    h = fio.read_header(path)
    k = fio.read_slice(path, s)
    nz = int((np.abs(k).max(axis=(0, 1)) > 0).sum())             # columnas de PE con datos
    # regla de antes (pico a 0,9), la del estudio del 2026-12-05 (datasets_reales sec. 9.3); con la
    # regla B el sigma minimo de la poblacion es el mismo (4,74 LSB con el RO sobremuestreado, sec. 9.4)
    fa = prep.prepare_frame(k, h.pe_measured, N_VIRTUAL, crop_os=False, masks=None)
    fb = prep.prepare_frame(k, h.pe_measured, N_VIRTUAL, crop_os=True, masks=None)
    row = dict(file=h.name, slice=s, group=group_of(h.acquisition), acq=h.acquisition, system=h.system,
               field_t=round(h.field_t, 2), coils=h.coils, ro=h.ro, pe=h.pe, pe_measured=h.pe_measured,
               pe_nonzero=nz, energy8=round(fa.energy, 5), band_ratio=round(fa.band_ratio, 4))
    for tag, fr in (("a", fa), ("b", fb)):
        for l, v in enumerate(fr.sigma_lsb):
            row[f"sigma_{tag}_v{l + 1}"] = round(float(v), 4)
        smin = float(fr.sigma_lsb.min())
        row[f"sigma_{tag}_min"] = round(smin, 4)
        row[f"loss16_{tag}_db"] = round(float(prep.quantization_loss_db(smin, 16)), 5)
        row[f"loss18_{tag}_db"] = round(float(prep.quantization_loss_db(smin, 18)), 6)
    return row


def summarize(rows):
    def stats(vals):
        v = np.array(vals)
        return f"min {v.min():6.2f}  p5 {np.percentile(v, 5):6.2f}  mediana {np.median(v):6.2f}"
    print(f"\n{len(rows)} cortes de {len({r['file'] for r in rows})} archivos")
    print("sigma de la virtual con menos ruido relativo (LSB de 16 bits)    [a: RO sobremuestreado | b: recortado]")
    keys = [("todos", lambda r: True)]
    keys += [(g, (lambda g: lambda r: r["group"] == g)(g)) for g in sorted({r["group"] for r in rows})]
    keys += [(f"{f:.1f} T", (lambda f: lambda r: r["field_t"] == f)(f)) for f in sorted({r["field_t"] for r in rows})]
    for name, sel in keys:
        sub = [r for r in rows if sel(r)]
        print(f"  {name:7s} ({len(sub):3d})  a: {stats([r['sigma_a_min'] for r in sub])}   |   b: {stats([r['sigma_b_min'] for r in sub])}")
    worst = min(rows, key=lambda r: r["sigma_b_min"])
    print(f"\npeor corte (b): {worst['file']} corte {worst['slice']} ({worst['acq']}, {worst['system']}, {worst['field_t']} T): "
          f"sigma {worst['sigma_b_min']:.2f} LSB -> perdida 16 b {worst['loss16_b_db']:.3f} dB, 18 b {worst['loss18_b_db']:.4f} dB")
    for thr in (1, 2, 4):
        n = sum(r["sigma_b_min"] < thr for r in rows)
        print(f"  cortes con sigma (b) < {thr} LSB: {n}")
    bad = [r for r in rows if abs(r["band_ratio"] - 1) > 0.2]
    print(f"control: franja de aire arriba/abajo fuera de 1 +- 0,2 en {len(bad)} cortes; "
          f"pe_medido != columnas con datos en {sum(r['pe_nonzero'] != r['pe_measured'] for r in rows)} cortes; "
          f"energia retenida con 8: min {min(r['energy8'] for r in rows):.3f}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data_dir", type=Path)
    ap.add_argument("--csv", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=4, help="procesos (cada uno con un hilo); 4 deja la PC usable")
    ap.add_argument("--max-files", type=int, default=0)
    a = ap.parse_args()
    files = fio.list_files(a.data_dir)
    if a.max_files:
        files = files[:a.max_files]
    tasks = [(str(f), s) for f in files for s in range(fio.read_header(f).slices)]
    print(f"{len(files)} archivos, {len(tasks)} cortes, {a.workers} procesos")
    t0 = time.time()
    rows = []
    with ProcessPoolExecutor(a.workers) as ex:
        for i, r in enumerate(ex.map(study_slice, tasks, chunksize=2), 1):
            rows.append(r)
            if i % 25 == 0 or i == len(tasks):
                print(f"  {i}/{len(tasks)} cortes ({time.time() - t0:.0f} s)", flush=True)
    print(f"listo en {time.time() - t0:.0f} s")
    a.csv.parent.mkdir(parents=True, exist_ok=True)
    with a.csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"CSV: {a.csv}")
    summarize(rows)
    return 0


if __name__ == "__main__":
    sys.exit(main())
