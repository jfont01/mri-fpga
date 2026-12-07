#!/usr/bin/env python3
"""
mask_real_study.py -- mascaras de la IFFT 2D (SCALE_MASK de las dos pasadas) con datos reales.

Para cada corte (fastmri_io.list_files) arma la trama de entrada del FPGA con
fastmri_prep.prepare_frame (8 virtuales, 1024 x 512, Q1.15, sobremuestreo del RO mantenido)
y la pasa por el modelo bit a bit de la fft2d (fft1d_r22sdf_fxp, nucleo 20/18/16,
ROUND_CONV = 1, como fft2d_mask_study). La ganancia g_l de cada virtual sale de:
  --gain B    (default) la regla B de fastmri_prep con las mascaras que se estudian: pico del
              k-space a 0,9 y g_l bajado si algun pico de etapa pasaria 0,95 (sec. 9.4);
  --gain pico la regla de antes (pico del k-space a 0,9), la de la corrida 1 de sec. 9.4.
Por cada par de mascaras mide:

  - saturaciones de cada pasada (tienen que ser 0) y el margen
        margen = 20 log10(1 / pico),  pico = max |componente| / fondo de escala en la pasada;
  - el error de la aritmetica de la FFT contra el ruido termico que ya trae el dato, en la
    imagen plegada:
        e      = salida bit a bit - IDFT exacta de la misma entrada cuantizada (con 2^-S)
        P_th   = potencia de la salida en la franja de aire del RO (solo ruido termico)
        margen_ruido = 10 log10(P_th / P_e)           (cuanto mas grande, mejor)
        perdida      = 10 log10(1 + P_e / P_th)  dB    (lo que empeora el SNR la FFT)
    por bobina virtual; se informa la peor.

Uso:
    python3 model/mask_real_study.py datasets/fastmri/brain_multicoil_val --csv <x.csv> [--masks 801,384 641,384] [--gain B|pico] [--workers 4]
"""
from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):     # un hilo por proceso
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

import fastmri_io as fio                                                       # noqa: E402
import fastmri_prep as prep                                                    # noqa: E402
import fft2d_ref as R                                                          # noqa: E402
from fft1d_r22sdf_fxp import Cfg, Stats, fft1d_r22sdf_fxp, load_twiddles      # noqa: E402
from fft2d_mask_study import CORE, FS, lazy_mask, popcount, unscaled_stage_peaks   # noqa: E402

N1, N2 = 1024, 512
TW_DIR = HERE.parent / "modules" / "fft1d_r22sdf" / "rtl" / "twiddles"
_TW = {}
MASKS = [(801, 384)]


def twiddles(n):
    if n not in _TW:
        _TW[n] = load_twiddles(TW_DIR / f"n{n}_tw18", n, 18)
    return _TW[n]


def run_fft2d(qr, qi, m1, m2):
    """Las dos pasadas bit a bit. Devuelve (salida [l, x, p] natural en fondo de escala, stats1, stats2)."""
    st1, st2 = Stats(), Stats()
    hr, hi = fft1d_r22sdf_fxp(qr, qi, Cfg(N=N1, SCALE_MASK=m1, **CORE), *twiddles(N1), st1)      # [l, k', j1]
    ar, ai = fft1d_r22sdf_fxp(np.swapaxes(hr, 1, 2), np.swapaxes(hi, 1, 2),
                              Cfg(N=N2, SCALE_MASK=m2, **CORE), *twiddles(N2), st2)              # [l, j1, j2]
    ib1, ib2 = np.argsort(R.bitrev_perm(N1)), np.argsort(R.bitrev_perm(N2))
    a = ((ar + 1j * ai) / FS)[:, ib1][:, :, ib2]
    return a, st1, st2


def study_slice(task):
    path, s, masks, gain = task
    h = fio.read_header(path)
    k = fio.read_slice(path, s)
    fr = prep.prepare_frame(k, h.pe_measured, masks=None)       # regla de antes: define el crecimiento
    qr, qi = prep.unpack_words(fr.words)                         # [l][PE][RO] = k_hw [l, k', r]
    xq = (qr + 1j * qi) / FS
    # franja de aire en x (RO). La salida del hardware (sin shifts) tiene los cuadrantes cambiados
    # respecto de la imagen centrada (H36): los cuartos externos del RO caen alrededor de x = N1/2.
    rows = (prep.noise_rows(N1) + N1 // 2) % N1
    row = dict(file=h.name, slice=s, group=("T2" if "T2" in h.acquisition else "FLAIR" if "FLAIR" in h.acquisition else "T1"),
               acq=h.acquisition, system=h.system, field_t=round(h.field_t, 2), sigma_in_min=round(float(fr.sigma_lsb.min()), 3))
    # picos sin escalar por etapa, en float (orden de tiempo; fondo de escala de la entrada = 1):
    # pasada 1 sobre la entrada; pasada 2 sobre la salida exacta de la pasada 1 sin escalar
    pk1 = unscaled_stage_peaks(xq, N1)
    h0 = R.idft_pass(xq, -1, 0)                                  # [l, k', x]
    pk2 = unscaled_stage_peaks(np.swapaxes(h0, 1, 2), N2)
    row.update({f"p1_s{j}": round(float(v), 5) for j, v in enumerate(pk1)})
    row.update({f"p2_s{j}": round(float(v), 5) for j, v in enumerate(pk2)})
    for m1, m2 in masks:
        s1, s2 = popcount(m1, 10), popcount(m2, 9)
        if gain == "B":                                          # g_l de la regla B con estas mascaras
            fb = prep.prepare_frame(k, h.pe_measured, masks=(m1, m2))
            qr, qi = prep.unpack_words(fb.words)
            xq = (qr + 1j * qi) / FS
            cut, sig = float(fb.cut_db.max()), float(fb.sigma_lsb.min())
        else:
            cut, sig = 0.0, float(fr.sigma_lsb.min())
        a, st1, st2 = run_fft2d(qr, qi, m1, m2)
        gold = np.swapaxes(R.fft2d_golden(xq, s1, s2), 1, 2)      # [l, x, p]
        e = a - gold
        p_e = np.mean(np.abs(e) ** 2, axis=(1, 2))
        p_th = np.mean(np.abs(gold[:, rows, :]) ** 2, axis=(1, 2))
        marg = 10 * np.log10(p_th / p_e)
        tag = f"{m1}_{m2}"
        pk1, pk2 = max(st1.peak.values()), max(st2.peak.values())
        row.update({f"cut_db_{tag}": round(cut, 2), f"sigma_min_{tag}": round(sig, 3),
                    f"sat1_{tag}": st1.total_sat, f"sat2_{tag}": st2.total_sat,
                    f"margin1_db_{tag}": round(float(-20 * np.log10(pk1)), 3),
                    f"margin2_db_{tag}": round(float(-20 * np.log10(pk2)), 3),
                    f"noise_margin_db_{tag}": round(float(marg.min()), 3),
                    f"loss_db_{tag}": round(float(10 * np.log10(1 + 1 / 10 ** (marg.min() / 10))), 4)})
    return row


def summarize(rows, masks):
    print(f"\n{len(rows)} cortes de {len({r['file'] for r in rows})} archivos")
    p1 = np.array([[r[f'p1_s{j}'] for j in range(10)] for r in rows]).max(0)
    p2 = np.array([[r[f'p2_s{j}'] for j in range(9)] for r in rows]).max(0)
    print('picos sin escalar, maximo de la poblacion (dB re fondo de escala):')
    print('  pasada 1: ' + ' '.join(f'{20 * np.log10(v):+.1f}' for v in p1))
    print('  pasada 2 (con la entrada de la pasada 1 sin escalar): ' + ' '.join(f'{20 * np.log10(v):+.1f}' for v in p2))
    for th in (1.0, 0.5):
        m1 = lazy_mask(p1, th)
        m2 = lazy_mask(p2 * 2.0 ** -popcount(m1, 10), th) if m1 is not None else None
        print(f'  mascaras lazy para el peor caso, theta = {th}: m1 = {m1}, m2 = {m2}' +
              (f' (S1 = {popcount(m1, 10)}, S2 = {popcount(m2, 9)})' if m1 is not None and m2 is not None else ''))
    for m1, m2 in masks:
        t = f"{m1}_{m2}"
        s1 = sum(r[f"sat1_{t}"] for r in rows)
        s2 = sum(r[f"sat2_{t}"] for r in rows)
        g1 = [r[f"margin1_db_{t}"] for r in rows]
        g2 = [r[f"margin2_db_{t}"] for r in rows]
        nm = [r[f"noise_margin_db_{t}"] for r in rows]
        w1 = min(rows, key=lambda r: r[f"margin1_db_{t}"])
        w2 = min(rows, key=lambda r: r[f"margin2_db_{t}"])
        wn = min(rows, key=lambda r: r[f"noise_margin_db_{t}"])
        print(f"mascaras {m1} / {m2} (S1 = {popcount(m1, 10)}, S2 = {popcount(m2, 9)}):")
        print(f"  saturaciones: pasada 1 {s1}, pasada 2 {s2} (componentes, en todos los cortes); "
              f"cortes que saturan: {sum(r[f'sat1_{t}'] + r[f'sat2_{t}'] > 0 for r in rows)}")
        cuts = np.array([r[f"cut_db_{t}"] for r in rows])
        print(f"  g_l bajado (regla B) en {int((cuts > 0.01).sum())} cortes, maximo {cuts.max():.1f} dB; "
              f"sigma de entrada minimo {min(r[f'sigma_min_{t}'] for r in rows):.2f} LSB")
        print(f"  margen pasada 1: min {min(g1):.2f} dB ({w1['file']} c{w1['slice']}), mediana {np.median(g1):.2f}")
        print(f"  margen pasada 2: min {min(g2):.2f} dB ({w2['file']} c{w2['slice']}), mediana {np.median(g2):.2f}")
        print(f"  error de la FFT por debajo del ruido termico: min {min(nm):.1f} dB ({wn['file']} c{wn['slice']}, "
              f"perdida {wn[f'loss_db_{t}']:.3f} dB), mediana {np.median(nm):.1f} dB")
        for g in ("T2", "FLAIR", "T1"):
            sub = [r for r in rows if r["group"] == g]
            if sub:
                print(f"    {g:5s} ({len(sub):3d}): margen 1 min {min(r[f'margin1_db_{t}'] for r in sub):5.2f}, "
                      f"margen 2 min {min(r[f'margin2_db_{t}'] for r in sub):5.2f}, "
                      f"ruido min {min(r[f'noise_margin_db_{t}'] for r in sub):5.1f} dB")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data_dir", type=Path)
    ap.add_argument("--csv", type=Path, required=True)
    ap.add_argument("--masks", nargs="*", default=[f"{a},{b}" for a, b in MASKS])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-files", type=int, default=0)
    ap.add_argument("--slices", default="all", help="all o mid (solo el corte del medio de cada archivo)")
    ap.add_argument("--gain", choices=("B", "pico"), default="B", help="regla de g_l (ver arriba)")
    a = ap.parse_args()
    masks = [tuple(int(x) for x in m.split(",")) for m in a.masks]
    files = fio.list_files(a.data_dir)[:a.max_files or None]
    tasks = []
    for f in files:
        n = fio.read_header(f).slices
        for s in ([n // 2] if a.slices == "mid" else range(n)):
            tasks.append((str(f), s, masks, a.gain))
    print(f"{len(files)} archivos, {len(tasks)} cortes, mascaras {masks}, regla de g_l {a.gain}, {a.workers} procesos", flush=True)
    t0 = time.time()
    rows = []
    with ProcessPoolExecutor(a.workers) as ex:
        for i, r in enumerate(ex.map(study_slice, tasks), 1):
            rows.append(r)
            if i % 25 == 0 or i == len(tasks):
                print(f"  {i}/{len(tasks)} cortes ({time.time() - t0:.0f} s)", flush=True)
    a.csv.parent.mkdir(parents=True, exist_ok=True)
    with a.csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"CSV: {a.csv}")
    summarize(rows, masks)
    return 0


if __name__ == "__main__":
    sys.exit(main())
