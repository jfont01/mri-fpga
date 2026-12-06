#!/usr/bin/env python3
"""
Candidatos de mascaras de la IFFT 2D con datos reales (fastMRI), bit a bit.

  A: mascara fija para el peor caso de la poblacion; g_l por el pico del k-space (0,9), como hoy.
  B: mascara mas chica + g_l de cada virtual bajado lo justo para que ningun pico de etapa
     (calculado en float con la mascara) pase THETA:
         g_l = min(0,9 / pico_k_l, THETA / r_l * 0,9 / pico_k_l),  r_l = max_etapa pico_l(etapa) * 2^-(escalas hasta la etapa)

Mide por corte y configuracion: saturaciones, pico, cuanto se bajo g (dB), sigma de entrada
y el margen del error de la FFT contra el ruido termico (franja de aire del RO en la grilla
del hardware: (noise_rows + 512) % 1024, por H36).

Uso: python3 mask_candidates.py <workers> <salida.csv> [subset|all] [config ...]
"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")
import csv, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
ROOT = Path("/home/jfont/Desktop/mri-fpga")
sys.path.insert(0, str(ROOT / "model"))
import fastmri_io as fio, fastmri_prep as prep, fft2d_ref as R          # noqa: E402
from fft2d_mask_study import FS, popcount, unscaled_stage_peaks, comp_peak, q15   # noqa: E402
import mask_real_study as M                                            # noqa: E402

THETA = 0.95
ALL_CONFIGS = {"A_845_168": (845, 168, False), "B_801_384": (801, 384, True),
               "B_962_128": (962, 128, True), "B_930_320": (930, 320, True)}
CONFIGS = list(ALL_CONFIGS)


def stage_gain(m1, m2):
    sc = np.array([(m1 >> j) & 1 for j in range(10)] + [(m2 >> j) & 1 for j in range(9)])
    return 2.0 ** -np.cumsum(sc)


def coil_peaks(x):
    """x [PE][RO] de una bobina -> 19 picos sin escalar (pasada 1 sobre RO, pasada 2 sobre PE)."""
    p1 = unscaled_stage_peaks(x[None], 1024)
    h0 = R.idft_pass(x[None], -1, 0)
    p2 = unscaled_stage_peaks(np.swapaxes(h0, 1, 2), 512)
    return np.concatenate([p1, p2])


def one(task):
    path, s, configs = task
    h = fio.read_header(path)
    k = fio.read_slice(path, s)
    psi, _, _ = prep.noise_cov(k, h.pe_measured)
    kw, _ = prep.whiten(k, psi)
    k8, _, _ = prep.compress(kw, 8)
    kp, _ = prep.zero_pad(k8, 1024, 1024)
    kaf = prep.undersample(kp, 2)                                       # [l, RO, PE/2]
    g0 = np.array([prep.AMP / comp_peak(kaf[l]) for l in range(8)])
    x0 = (kaf * g0[:, None, None]).transpose(0, 2, 1)                   # [l][PE][RO], pico 0,9 (como prepare_frame)
    sig0 = prep.SIGMA_WHITE * g0 * FS
    P = np.stack([coil_peaks(x0[l]) for l in range(8)])                # [l, 19]
    rows_air = (prep.noise_rows(1024) + 512) % 1024
    out = dict(file=h.name, slice=s, group=("T2" if "T2" in h.acquisition else "FLAIR" if "FLAIR" in h.acquisition else "T1"),
               sigma0_min=round(float(sig0.min()), 3), growth_db=round(float(20 * np.log10(P[:, -1].max())), 2))
    for tag in configs:
        m1, m2, adapt = ALL_CONFIGS[tag]
        r = (P * stage_gain(m1, m2)).max(1)
        f = np.minimum(1.0, THETA / r) if adapt else np.ones(8)
        qr, qi = q15(x0 * f[:, None, None])
        xq = (qr + 1j * qi) / FS
        a, st1, st2 = M.run_fft2d(qr, qi, m1, m2)
        gold = np.swapaxes(R.fft2d_golden(xq, popcount(m1, 10), popcount(m2, 9)), 1, 2)
        p_e = np.mean(np.abs(a - gold) ** 2, axis=(1, 2))
        p_th = np.mean(np.abs(gold[:, rows_air, :]) ** 2, axis=(1, 2))
        marg = 10 * np.log10(p_th / p_e)
        sig = sig0 * f
        out.update({f"sat_{tag}": st1.total_sat + st2.total_sat,
                    f"pk_{tag}": round(float(max(max(st1.peak.values()), max(st2.peak.values()))), 4),
                    f"cut_db_{tag}": round(float(-20 * np.log10(f.min())), 2),
                    f"sigma_min_{tag}": round(float(sig.min()), 3),
                    f"nm_db_{tag}": round(float(marg.min()), 2),
                    f"loss_fft_db_{tag}": round(float(10 * np.log10(1 + 10 ** (-marg.min() / 10))), 4),
                    f"loss_in_db_{tag}": round(float(prep.quantization_loss_db(sig.min(), 16)), 4)})
    return out


def main():
    workers, out = int(sys.argv[1]), Path(sys.argv[2])
    mode = sys.argv[3] if len(sys.argv) > 3 else "subset"
    configs = sys.argv[4:] or CONFIGS
    rows = list(csv.DictReader(open(ROOT / "datasets/fastmri/estudios/mascaras_801_384.csv")))
    if mode == "all":
        idx = range(len(rows))
    else:   # los 12 de menos ruido, los 10 que mas crecen y 14 al azar (semilla 1)
        sig = np.array([float(r["sigma_in_min"]) for r in rows])
        gr = np.array([float(r["p2_s8"]) for r in rows])
        rng = np.random.default_rng(1)
        idx = list(np.argsort(sig)[:12]) + list(np.argsort(-gr)[:10]) + list(rng.choice(len(rows), 14, replace=False))
    seen, tasks = set(), []
    data = ROOT / "datasets/fastmri/brain_multicoil_val"
    for i in idx:
        key = (rows[i]["file"], int(rows[i]["slice"]))
        if key not in seen:
            seen.add(key)
            tasks.append((str(data / (key[0] + ".h5")), key[1], configs))
    print(f"{len(tasks)} cortes, configuraciones {configs}", flush=True)
    t0, res = time.time(), []
    with ProcessPoolExecutor(workers) as ex:
        for i, r in enumerate(ex.map(one, tasks), 1):
            res.append(r)
            if i % 10 == 0 or i == len(tasks):
                print(f"  {i}/{len(tasks)} ({time.time() - t0:.0f} s)", flush=True)
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(res[0]))
        w.writeheader()
        w.writerows(res)
    for tag in configs:
        nm = np.array([r[f"nm_db_{tag}"] for r in res])
        lf = np.array([r[f"loss_fft_db_{tag}"] for r in res])
        print(f"{tag}: cortes con saturacion {sum(r[f'sat_{tag}'] > 0 for r in res)}, pico max {max(r[f'pk_{tag}'] for r in res):.3f}, "
              f"g bajado en {sum(r[f'cut_db_{tag}'] > 0.01 for r in res)} cortes (max {max(r[f'cut_db_{tag}'] for r in res):.1f} dB), "
              f"sigma min {min(r[f'sigma_min_{tag}'] for r in res):.2f} LSB, margen min {nm.min():.1f} / mediana {np.median(nm):.1f} dB, "
              f"perdida FFT max {lf.max():.3f} / mediana {np.median(lf):.4f} dB, perdida entrada max {max(r[f'loss_in_db_{tag}'] for r in res):.3f} dB")
        for g in ("T2", "FLAIR", "T1"):
            sub = [r for r in res if r["group"] == g]
            if sub:
                print(f"    {g:5s} ({len(sub):3d}): margen min {min(r[f'nm_db_{tag}'] for r in sub):5.1f} dB, saturan {sum(r[f'sat_{tag}'] > 0 for r in sub)}")


if __name__ == "__main__":
    main()
