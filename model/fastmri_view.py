#!/usr/bin/env python3
"""
fastmri_view.py -- figuras de un corte de fastMRI y de la trama que entraria al FPGA.

Figura 1 (lo que trae el archivo): |k-space| de una bobina, RSS de todo el FOV (con la
franja de aire del sobremuestreo del RO), la reconstruccion de fastMRI, la fase, la
correlacion del ruido entre bobinas, el histograma del ruido y 6 bobinas por separado.

Figura 2 (lo que va a la DDR): 4 de las 8 virtuales, la energia retenida, la trama de la
virtual 1 en LSB ([linea de PE][muestra de RO]), la imagen sin submuestrear, la imagen
plegada con Af = 2 y las amplitudes de las muestras medidas. Usa fastmri_prep.prepare_frame.

Las figuras son de datos de fastMRI: NO van al repo (es publico y el DUA no permite
redistribuir); por defecto se guardan en datasets/fastmri/figuras/ (en el .gitignore).

Uso:
    python3 model/fastmri_view.py <archivo.h5> [--slice S] [--out datasets/fastmri/figuras]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import fastmri_io as fio          # noqa: E402
import fastmri_prep as prep       # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("file", type=Path)
    ap.add_argument("--slice", type=int, default=None)
    ap.add_argument("--out", type=Path, default=HERE.parent / "datasets" / "fastmri" / "figuras")
    a = ap.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    matplotlib.rcParams["axes.titlesize"] = 9.5
    import matplotlib.pyplot as plt

    h = fio.read_header(a.file)
    sl = h.slices // 2 if a.slice is None else a.slice
    k = fio.read_slice(a.file, sl)
    ref = fio.read_reference(a.file, sl)
    L, ro, pe = k.shape
    ext = [0, h.fov_pe_mm, h.fov_ro_mm, 0]
    a.out.mkdir(parents=True, exist_ok=True)

    # ---------------------------------------------------------------- figura 1
    img = prep.ift2c(k)
    rss = np.sqrt((np.abs(img) ** 2).sum(0))
    psi, _, ratio = prep.noise_cov(k, h.pe_measured)
    corr = np.abs(psi) / np.sqrt(np.outer(np.diag(psi).real, np.diag(psi).real))
    rows = prep.noise_rows(ro)
    noise = img[:, rows, :].real.ravel()
    fig, ax = plt.subplots(2, 6, figsize=(19, 8.5))
    fig.suptitle(f"fastMRI {h.name}, corte {sl} de {h.slices}: {h.acquisition}, {L} bobinas, {h.system} {h.field_t:.1f} T, "
                 f"k-space {ro} RO x {pe} PE ({h.pe_measured} medidas), complex64", fontsize=12)
    ax[0, 0].imshow(np.log10(np.abs(k[0]) + 1e-12), cmap="gray", aspect="auto")
    ax[0, 0].set_title("|k-space| bobina 0 (log), centrado"); ax[0, 0].set_xlabel("PE"); ax[0, 0].set_ylabel("RO")
    ax[0, 1].imshow(rss, cmap="gray", extent=ext)
    for y in (h.fov_ro_mm / 4, 3 * h.fov_ro_mm / 4):
        ax[0, 1].axhline(y, color="r", lw=0.8)
    ax[0, 1].set_title(f"RSS, todo el FOV ({h.fov_ro_mm:.0f} x {h.fov_pe_mm:.0f} mm)\nentre las rojas: mitad central del RO")
    ax[0, 1].set_xlabel("PE (mm)"); ax[0, 1].set_ylabel("RO (mm)")
    ax[0, 2].imshow(ref, cmap="gray"); ax[0, 2].set_title(f"reconstruction_rss de fastMRI\n{ref.shape[0]} x {ref.shape[1]}")
    ax[0, 3].imshow(np.angle(img[0]), cmap="twilight", extent=ext); ax[0, 3].set_title("fase de la bobina 0")
    im = ax[0, 4].imshow(corr, vmin=0, vmax=1); ax[0, 4].set_title("correlacion del ruido entre bobinas")
    plt.colorbar(im, ax=ax[0, 4], fraction=0.046)
    ax[0, 5].hist(noise / noise.std(), bins=120, color="gray"); ax[0, 5].set_yticks([])
    ax[0, 5].set_title(f"ruido en la franja de aire (Re)\narriba/abajo = {ratio:.2f}")
    for j, l in enumerate(np.linspace(0, L - 1, 6).astype(int)):
        ax[1, j].imshow(np.abs(img[l]), cmap="gray", extent=ext); ax[1, j].set_title(f"|imagen| bobina {l}")
    for x in list(ax[1]) + [ax[0, 2], ax[0, 3]]:
        x.set_xticks([]); x.set_yticks([])
    fig.tight_layout()
    f1 = a.out / f"1_fastmri_{h.name}_s{sl}.png"
    fig.savefig(f1, dpi=110); plt.close(fig)

    # ---------------------------------------------------------------- figura 2
    fr = prep.prepare_frame(k, h.pe_measured)
    kw, _ = prep.whiten(k, prep.noise_cov(k, h.pe_measured)[0])
    k8 = np.einsum("ij,jrp->irp", fr.p, kw)
    i8 = prep.ift2c(k8)
    kp, (r0, p0) = prep.zero_pad(k8)
    kaf = prep.undersample(kp)
    re, imq = prep.unpack_words(fr.words)                       # [bobina][PE][RO]
    meas = np.zeros(kp.shape[1:], bool)
    meas[r0:r0 + ro, p0:p0 + pe] = np.abs(k8[0]) > 0
    meas = meas[:, 0::2].T                                      # [PE][RO]
    v = np.abs(np.concatenate([re[:, meas].ravel(), imq[:, meas].ravel()]))
    _, s, _ = np.linalg.svd(kw.reshape(L, -1), full_matrices=False)
    fig, ax = plt.subplots(2, 5, figsize=(19, 8.5))
    fig.suptitle(f"Trama de entrada del FPGA: 8 virtuales x 512 lineas de PE x 1024 muestras de RO x 32 bits = "
                 f"{fr.words.nbytes / 2**20:.0f} MiB   (sigma del ruido de la virtual 1: {fr.sigma_lsb[0]:.1f} LSB)", fontsize=12)
    for j in range(4):
        ax[0, j].imshow(np.abs(i8[2 * j]), cmap="gray", extent=ext); ax[0, j].set_title(f"|imagen| virtual {2 * j + 1}")
        ax[0, j].set_xticks([]); ax[0, j].set_yticks([])
    ax[0, 4].plot(np.arange(1, L + 1), 100 * np.cumsum(s ** 2) / np.sum(s ** 2), "o-", ms=3)
    ax[0, 4].axvline(8, color="r", lw=0.8); ax[0, 4].grid(alpha=0.3)
    ax[0, 4].set_title(f"energia retenida (%) vs virtuales\ncon 8: {100 * fr.energy:.1f} %"); ax[0, 4].set_xlabel("virtuales")
    mag = np.abs(re[0].astype(float)) + np.abs(imq[0].astype(float))
    im = ax[1, 0].imshow(np.log10(mag + 1), cmap="magma", aspect="auto")
    ax[1, 0].set_title("a la DDR: virtual 1, log10(|Re|+|Im|+1)\nfuera del rectangulo: ceros del relleno")
    ax[1, 0].set_xlabel("muestra de RO"); ax[1, 0].set_ylabel("linea de PE"); plt.colorbar(im, ax=ax[1, 0], fraction=0.046)
    ax[1, 1].imshow(np.abs(prep.ift2c(kp[0])), cmap="gray", extent=ext)
    ax[1, 1].set_title("virtual 1 sin submuestrear, 1024 x 1024\n(mismo FOV, interpolada)")
    ax[1, 2].imshow(np.abs(prep.ift2c(kaf[0])), cmap="gray", extent=[0, h.fov_pe_mm / 2, h.fov_ro_mm, 0])
    ax[1, 2].set_title(f"virtual 1 con Af = 2: PLEGADA, 1024 x 512\n(FOV de PE: {h.fov_pe_mm / 2:.0f} mm)")
    for x in (ax[1, 1], ax[1, 2]):
        x.set_xticks([]); x.set_yticks([])
    bins = np.r_[0, 2 ** np.arange(0, 16)]
    cnt, _ = np.histogram(v, bins=bins)
    ax[1, 3].bar(np.arange(len(cnt)), 100 * cnt / v.size)
    ax[1, 3].set_xticks(np.arange(len(cnt))[::2]); ax[1, 3].set_xticklabels([str(b) for b in bins[:-1:2]], fontsize=7)
    ax[1, 3].set_title("|Re|, |Im| de las muestras MEDIDAS (%)"); ax[1, 3].set_xlabel("LSB (bin = [desde, siguiente potencia de 2))")
    ax[1, 4].axis("off")
    ax[1, 4].text(0, 1, (f"Por trama:\n  8 x 512 x 1024 x 32 bits = {fr.words.nbytes / 2**20:.0f} MiB\n"
                         f"  orden [bobina][linea PE][muestra RO]\n  palabra {{im[15:0], re[15:0]}}, Q1.15\n\n"
                         f"De donde sale:\n  {L} bobinas -> blanqueo -> SVD -> 8\n"
                         f"  {ro} RO -> 1024 ({1024 - ro} ceros)\n  {pe} PE -> 1024 ({1024 - pe} ceros) -> 512 (Af = 2)\n"
                         f"  pico de cada virtual a 0,9 -> Q1.15\n\n"
                         f"Muestras medidas: {100 * meas.mean():.1f} %\n"
                         f"Medidas: mediana {np.median(v):.0f} LSB, max {v.max()}\n"
                         f"sigma (LSB) de las 8 virtuales:\n  " + " ".join(f"{x:.1f}" for x in fr.sigma_lsb)),
                  va="top", family="monospace", fontsize=9.5)
    fig.tight_layout()
    f2 = a.out / f"2_entrada_fpga_{h.name}_s{sl}.png"
    fig.savefig(f2, dpi=110); plt.close(fig)
    print(f"{f1}\n{f2}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
