#!/usr/bin/env python3
"""
fastmri_prep.py -- de un corte de fastMRI a la entrada del FPGA (doc/datasets_reales.md sec. 3, sec. 4, sec. 9).

Cadena (decisiones de Julian del 2026-11-29, datasets_reales sec. 9):

    K (L, RO, PE), centrado, L = 12..20 bobinas
      -> Psi_k: covarianza del ruido POR MUESTRA de k-space, estimada en la imagen,
                en los cuartos externos del RO (aire: el RO viene sobremuestreado x2)
      -> blanqueo:  Kw = W K,  W = chol(Psi_k)^-1   (ruido blanco, var. compleja 1)
      -> compresion: K8 = P Kw, P = 8 primeros vectores singulares (una matriz por corte)
      -> [opcion b: recortar el sobremuestreo del RO]
      -> zero-padding centrado a 1024 x 1024 (DC en 512, 512)
      -> Af = 2: lineas pares de PE (la de DC es par)
      -> g_l = 0,9 / pico de cada bobina (pico = max(|Re|, |Im|), como fft2d_mask_study),
         y si con las mascaras del hardware (801 / 384) algun pico de etapa de la IFFT 2D
         pasaria THETA = 0,95, g_l se baja lo justo (regla B: decision de Julian del
         2026-12-06, datasets_reales sec. 9.4; masks = None vuelve a la regla de antes)
      -> Q1.15 (rint al par, saturacion), palabras {im[15:0], re[15:0]}
      -> orden de la DDR: [bobina][linea de PE][muestra de RO]

Detalle importante (verificado en el self-test): fastMRI rellena con ceros algunas
columnas de PE (p. ej. 224 medidas de 320). En la imagen el ruido por pixel queda
multiplicado por pe_medido / pe, asi que la covarianza estimada en la imagen se corrige
por pe / pe_medido para que sea la de una muestra MEDIDA del k-space.

Convenciones: transformadas centradas y "ortho" (sigma por muestra = sigma por pixel).

Uso:
    python3 model/fastmri_prep.py                 # self-test (datos sinteticos)
"""
from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import fft2d_ref as R                                                    # noqa: E402
from fft2d_mask_study import FS, comp_peak, q15, unscaled_stage_peaks     # noqa: E402

AMP = 0.9                    # pico de cada bobina a la entrada, en fondo de escala (como la fft2d)
SIGMA_WHITE = 1 / np.sqrt(2)  # sigma por componente despues de blanquear (varianza compleja 1)
MASKS = (801, 384)           # SCALE_MASK de las dos pasadas de la fft2d (regla B de g_l)
THETA = 0.95                 # regla B: pico maximo permitido en cualquier etapa, en fondo de escala


# --------------------------------------------------------------- transformadas
def ift2c(k: np.ndarray) -> np.ndarray:
    """k-space centrado -> imagen centrada, ortho, sobre los dos ultimos ejes."""
    ax = (-2, -1)
    return np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(k, axes=ax), norm="ortho", axes=ax), axes=ax)


def ft2c(x: np.ndarray) -> np.ndarray:
    """imagen centrada -> k-space centrado, ortho."""
    ax = (-2, -1)
    return np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(x, axes=ax), norm="ortho", axes=ax), axes=ax)


# ----------------------------------------------------------------------- ruido
def noise_rows(ro: int, margin: int = 8) -> np.ndarray:
    """Filas de la imagen en los cuartos externos del RO, lejos del borde y de la mitad central."""
    q = ro // 4
    return np.r_[margin:q - margin, ro - q + margin:ro - margin]


def noise_cov(k: np.ndarray, pe_measured: int | None = None, margin: int = 8):
    """
    Covarianza del ruido entre bobinas por muestra MEDIDA de k-space, estimada en la
    franja de aire de la imagen. Devuelve (Psi_k, cantidad de muestras, cociente de
    varianza entre la franja de arriba y la de abajo: ~1 si las dos son solo ruido).
    """
    L, ro, pe = k.shape
    img = ift2c(k)
    rows = noise_rows(ro, margin)
    n = img[:, rows, :].reshape(L, -1)
    psi = n @ n.conj().T / n.shape[1]
    half = len(rows) // 2
    top = img[:, rows[:half], :].reshape(L, -1)
    bot = img[:, rows[half:], :].reshape(L, -1)
    ratio = float(np.mean(np.abs(top) ** 2) / np.mean(np.abs(bot) ** 2))
    if pe_measured is not None and pe_measured < pe:
        psi = psi * (pe / pe_measured)          # ruido solo en las columnas medidas
    return psi, n.shape[1], ratio


def whiten(k: np.ndarray, psi: np.ndarray):
    """Kw = W K con W = chol(Psi)^-1: el ruido queda blanco, varianza compleja 1."""
    w = np.linalg.inv(np.linalg.cholesky(psi))
    return np.einsum("ij,jrp->irp", w, k), w


def compress(kw: np.ndarray, n: int = 8):
    """SVD de todo el corte: P (n x L) con filas ortonormales; devuelve (K_n, P, energia retenida)."""
    L = kw.shape[0]
    if n > L:
        raise ValueError(f"no se pueden sacar {n} virtuales de {L} bobinas")
    u, s, _ = np.linalg.svd(kw.reshape(L, -1), full_matrices=False)
    p = u[:, :n].conj().T
    return np.einsum("ij,jrp->irp", p, kw), p, float(np.sum(s[:n] ** 2) / np.sum(s ** 2))


def crop_ro_oversampling(k: np.ndarray) -> np.ndarray:
    """Opcion (b): recorta la mitad central del RO en la imagen y vuelve a k-space (RO/2 muestras)."""
    ro = k.shape[1]
    q = ro // 4
    return ft2c(ift2c(k)[:, q:ro - q, :])


# ---------------------------------------------------------------- forma del FPGA
def zero_pad(k: np.ndarray, n_ro: int = 1024, n_pe: int = 1024):
    """Relleno centrado: la muestra (RO//2, PE//2) del dato queda en (n_ro//2, n_pe//2)."""
    L, ro, pe = k.shape
    if ro > n_ro or pe > n_pe:
        raise ValueError(f"{ro} x {pe} no entra en {n_ro} x {n_pe}")
    r0, p0 = n_ro // 2 - ro // 2, n_pe // 2 - pe // 2
    out = np.zeros((L, n_ro, n_pe), dtype=complex)
    out[:, r0:r0 + ro, p0:p0 + pe] = k
    return out, (r0, p0)


def undersample(kp: np.ndarray, af: int = 2) -> np.ndarray:
    """Af retrospectivo: una de cada af lineas de PE, incluida la de DC."""
    n_pe = kp.shape[-1]
    if (n_pe // 2) % af:
        raise ValueError("la linea de DC tiene que ser multiplo de af")
    return kp[..., 0::af]


def stage_peaks(x: np.ndarray) -> np.ndarray:
    """
    Picos de componente (max |Re|, |Im|) de la IFFT 2D del hardware SIN escalar, despues de
    cada etapa radix-2, en float. x: [bobina][linea de PE][muestra de RO] (el orden de la DDR),
    en fondo de escala. Devuelve [bobina, log2 N1 + log2 N2]: las etapas de la pasada 1 (sobre
    el RO) y despues las de la pasada 2 (sobre el PE, con la pasada 1 sin escalar).
    """
    n2, n1 = x.shape[-2:]
    out = []
    for xl in x:
        p1 = unscaled_stage_peaks(xl[None], n1)
        h = R.idft_pass(xl[None], -1, 0)                            # pasada 1 exacta: [1][PE][x]
        p2 = unscaled_stage_peaks(np.swapaxes(h, 1, 2), n2)
        out.append(np.concatenate([p1, p2]))
    return np.array(out)


def mask_gains(masks, n1: int, n2: int) -> np.ndarray:
    """2^-(escalas hechas hasta cada etapa, inclusive) con SCALE_MASK = (m1, m2); bit i = etapa i en orden de tiempo."""
    m1, m2 = masks
    b1, b2 = n1.bit_length() - 1, n2.bit_length() - 1
    sc = [(m1 >> j) & 1 for j in range(b1)] + [(m2 >> j) & 1 for j in range(b2)]
    return 2.0 ** -np.cumsum(sc)


def normalize_q15(k: np.ndarray, amp: float = AMP, masks=MASKS, theta: float = THETA):
    """
    g_l y Q1.15 de cada bobina; k: [bobina][RO][PE] (despues de undersample).

        g0_l = amp / pico del k-space de la bobina l
        r_l  = max sobre las etapas de  pico_l(etapa) * 2^-(escalas hasta esa etapa),
               con la bobina multiplicada por g0_l y las mascaras del hardware
        g_l  = g0_l * min(1, theta / r_l)        (regla B; con masks = None, g_l = g0_l)

    Devuelve (re, im) enteros Q1.15 en el orden de k, y g.
    """
    g = np.array([amp / comp_peak(k[l]) for l in range(k.shape[0])])
    if masks is not None:
        x = (k * g[:, None, None]).transpose(0, 2, 1)             # [bobina][PE][RO]
        r = (stage_peaks(x) * mask_gains(masks, x.shape[2], x.shape[1])).max(axis=1)
        g = g * np.minimum(1.0, theta / r)
    qr, qi = q15(k * g[:, None, None])
    return qr, qi, g


def pack_words(qr: np.ndarray, qi: np.ndarray) -> np.ndarray:
    """{im[15:0], re[15:0]} en uint32, como los puertos de la FFT y el buffer de U''."""
    return (((qi.astype(np.int64) & 0xFFFF) << 16) | (qr.astype(np.int64) & 0xFFFF)).astype(np.uint32)


def unpack_words(w: np.ndarray):
    w = w.astype(np.int64)
    re = ((w & 0xFFFF) ^ 0x8000) - 0x8000
    im = (((w >> 16) & 0xFFFF) ^ 0x8000) - 0x8000
    return re, im


@dataclass
class Frame:
    words: np.ndarray            # uint32 [bobina][linea de PE][muestra de RO]  (lo que va a la DDR)
    g: np.ndarray                # ganancia de cada virtual (entra en U'')
    p: np.ndarray                # matriz de compresion (8 x L)
    w: np.ndarray                # matriz de blanqueo (L x L)
    energy: float                # energia retenida por las virtuales (blanqueado)
    peak: np.ndarray             # pico de cada virtual (max |Re|, |Im|), antes de normalizar
    sigma_lsb: np.ndarray        # sigma del ruido por componente en LSB de Q1.15, por virtual
    band_ratio: float            # varianza franja de arriba / de abajo (control: ~1)
    meta: dict = field(default_factory=dict)
    cut_db: np.ndarray | None = None   # regla B: cuanto se bajo g_l respecto de 0,9 / pico, en dB (0 = nada)


def prepare_frame(k: np.ndarray, pe_measured: int | None = None, n_virtual: int = 8,
                  crop_os: bool = False, n_ro: int = 1024, n_pe: int = 1024, af: int = 2,
                  masks=MASKS, theta: float = THETA) -> Frame:
    """
    Un corte de fastMRI -> trama de entrada del FPGA (ver el docstring del modulo).
    masks / theta: regla B de g_l (normalize_q15); masks = None, la regla de antes (pico a 0,9).
    """
    psi, nsamp, ratio = noise_cov(k, pe_measured)
    kw, w = whiten(k, psi)
    k8, p, energy = compress(kw, n_virtual)
    if crop_os:
        k8 = crop_ro_oversampling(k8)
    kp, (r0, p0) = zero_pad(k8, n_ro, n_pe)
    kaf = undersample(kp, af)
    qr, qi, g = normalize_q15(kaf, AMP, masks, theta)
    peak = np.array([comp_peak(kaf[l]) for l in range(kaf.shape[0])])
    cut_db = 20 * np.log10(AMP / (g * peak))                     # 0 donde la regla B no bajo nada
    sigma_lsb = SIGMA_WHITE * g * FS                 # sigma por componente (1/sqrt2) * g, en LSB
    words = pack_words(qr, qi).transpose(0, 2, 1)    # [bobina][PE][RO]
    return Frame(words=np.ascontiguousarray(words), g=g, p=p, w=w, energy=energy, peak=peak,
                 sigma_lsb=sigma_lsb, band_ratio=ratio,
                 meta=dict(noise_samples=nsamp, pad_offset=(r0, p0), shape_in=k.shape, crop_os=crop_os,
                           masks=masks, theta=theta),
                 cut_db=cut_db)


def quantization_loss_db(sigma_lsb, nb: int = 16) -> np.ndarray:
    """Perdida de la imagen por cuantizar la entrada a nb bits (forma cerrada de sec. 4.4; nb = 16 es la referencia)."""
    s = np.asarray(sigma_lsb, dtype=float) * 2.0 ** (nb - 16)
    return 10 * np.log10(1 + 1 / (12 * s ** 2))


# ----------------------------------------------------------------- self-test
def _selftest() -> int:
    ok = True

    def check(name, cond, extra=""):
        nonlocal ok
        ok &= bool(cond)
        print(f"  [{'OK' if cond else 'FALLA'}] {name} {extra}")

    print("fastmri_prep: self-test (datos sinteticos)")
    rng = np.random.default_rng(5)
    L, ro, pe, pe_meas = 12, 256, 160, 112
    # objeto liso en la mitad central del RO, con sensibilidades distintas por bobina
    y, x = np.mgrid[:ro, :pe]
    obj = np.exp(-(((y - ro / 2) / (ro / 7)) ** 2 + ((x - pe / 2) / (pe / 3.5)) ** 2) ** 2) * (np.abs(y - ro / 2) < ro / 4 - 4)
    sens = np.stack([np.exp(1j * 0.3 * l) * np.exp(-((x - pe * (l + 0.5) / L) / (pe / 3)) ** 2) for l in range(L)])
    k_sig = ft2c(sens * obj)
    a = rng.standard_normal((L, L)) + 1j * rng.standard_normal((L, L))
    psi_true = 0.5 * (a @ a.conj().T) / L + 0.5 * np.eye(L)            # covarianza compleja por muestra
    c = np.linalg.cholesky(psi_true)
    sig = 2e-3

    def noise():
        z = (rng.standard_normal((L, ro, pe)) + 1j * rng.standard_normal((L, ro, pe))) / np.sqrt(2)
        return sig * np.einsum("ij,jrp->irp", c, z)

    # 1) ortho: sigma por muestra = sigma por pixel
    n1 = noise()
    check("ortho conserva sigma (k-space -> imagen)", abs(np.std(ift2c(n1)) / np.std(n1) - 1) < 0.01)
    # 2) relleno de fastMRI: columnas de PE en cero; la correccion pe / pe_medido recupera Psi_k
    k = k_sig + noise()
    lo = (pe - pe_meas) // 2
    k[:, :, :lo] = 0
    k[:, :, lo + pe_meas:] = 0
    psi_raw, ns, ratio = noise_cov(k)
    psi_k, _, _ = noise_cov(k, pe_meas)
    e_raw = np.abs(np.diag(psi_raw).real / np.diag(sig ** 2 * psi_true).real - 1).max()
    e_cor = np.abs(psi_k / (sig ** 2) - psi_true).max() / np.abs(psi_true).max()
    check("Psi sin corregir sale chica por el relleno (x pe_medido/pe)", abs(np.mean(np.diag(psi_raw).real / np.diag(sig ** 2 * psi_true).real) - pe_meas / pe) < 0.03,
          f"(cociente {np.mean(np.diag(psi_raw).real / np.diag(sig ** 2 * psi_true).real):.3f}, esperado {pe_meas / pe:.3f})")
    check("Psi corregida = la verdadera", e_cor < 0.05, f"(error relativo max {e_cor:.3f}, {ns} muestras)")
    check("franja de aire solo ruido (arriba / abajo ~ 1)", abs(ratio - 1) < 0.05, f"({ratio:.3f})")
    # 3) blanqueo: ruido de OTRA realizacion queda con covarianza ~ I
    kw, w = whiten(k, psi_k)
    n2 = noise() / sig
    n2[:, :, :lo] = 0
    n2[:, :, lo + pe_meas:] = 0
    nw = np.einsum("ij,jrp->irp", w * sig, n2)[:, :, lo:lo + pe_meas].reshape(L, -1)
    cw = nw @ nw.conj().T / nw.shape[1]
    check("blanqueo: cov del ruido ~ I (fuera de la muestra)", np.abs(cw - np.eye(L)).max() < 0.05, f"(max |cov - I| = {np.abs(cw - np.eye(L)).max():.3f})")
    # 4) compresion: P con filas ortonormales; el ruido sigue blanco
    k8, p, energy = compress(kw, 8)
    check("P P^H = I", np.allclose(p @ p.conj().T, np.eye(8), atol=1e-12))
    n8 = p @ nw
    c8 = n8 @ n8.conj().T / n8.shape[1]
    check("ruido de las 8 virtuales blanco", np.abs(c8 - np.eye(8)).max() < 0.05, f"(energia retenida {100 * energy:.1f} %)")
    # 5) zero-padding: DC al centro, pico y ruido por muestra iguales
    kp, (r0, p0) = zero_pad(k8, 512, 512)
    check("DC del dato en (n/2, n/2)", kp[0, 256, 256] == k8[0, ro // 2, pe // 2])
    check("pico igual despues del relleno", comp_peak(kp) == comp_peak(k8))
    kaf = undersample(kp, 2)
    check("Af = 2: lineas pares de PE, incluida la de DC", kaf.shape[-1] == 256 and kaf[0, 256, 128] == kp[0, 256, 256])
    # 6) recorte del sobremuestreo: mismo ruido por muestra, pico mas alto
    nn = np.einsum("ij,jrp->irp", w, noise())
    nc = crop_ro_oversampling(nn)
    check("recortar el RO no cambia sigma por muestra", abs(np.std(nc) / np.std(nn) - 1) < 0.02, f"({np.std(nc) / np.std(nn):.3f})")
    check("recortar el RO sube el pico (objeto en la mitad central)", comp_peak(crop_ro_oversampling(k8)) > comp_peak(k8))
    # 7) Q1.15 y empaquetado
    qr, qi, g = normalize_q15(kaf, masks=None)
    mx = max(np.abs(qr).max(), np.abs(qi).max())
    check("pico de cada bobina en 0,9 del fondo de escala", abs(mx - round(AMP * FS)) <= 1, f"(max {mx})")
    wd = pack_words(qr, qi)
    r2, i2 = unpack_words(wd)
    check("pack/unpack {im, re}", np.array_equal(r2, qr) and np.array_equal(i2, qi))
    # 8) la cadena completa y sigma en LSB
    fr = prepare_frame(k, pe_meas, n_virtual=8, n_ro=512, n_pe=512, masks=None)
    check("trama: forma [bobina][PE][RO] y uint32", fr.words.shape == (8, 256, 512) and fr.words.dtype == np.uint32)
    s_expected = SIGMA_WHITE * AMP / fr.peak * FS
    check("sigma en LSB = (1/sqrt2) * 0,9 / pico * 2^15", np.allclose(fr.sigma_lsb, s_expected))
    # 9) perdida por cuantizar: forma cerrada contra la tabla de sec. 4.4 (simulacion del fantoma)
    tab = {4.8: 0.02, 2.4: 0.06, 1.0: 0.37, 0.5: 1.32, 0.24: 3.85}
    err = max(abs(quantization_loss_db(s) - v) for s, v in tab.items())
    check("perdida 10 log10(1 + 1/(12 s^2)) ~ tabla de sec. 4.4", err < 0.1, f"(max diferencia {err:.3f} dB)")
    # 10) regla B de g_l, con la trama de tamano real y la fft2d bit a bit (801 / 384)
    _selftest_rule_b(check, k, pe_meas)
    print("== OK" if ok else "== FALLA")
    return 0 if ok else 1


def _selftest_rule_b(check, k, pe_meas) -> None:
    import mask_real_study as M                                  # usa este modulo: import tardio
    fa = prepare_frame(k, pe_meas, masks=None)                   # regla de antes
    fb = prepare_frame(k, pe_meas)                               # regla B (default)
    x = (fa.words.shape[2], fa.words.shape[1])
    gains = mask_gains(MASKS, *x)

    def peaks_of(fr):
        re, im = unpack_words(fr.words)
        return (stage_peaks((re + 1j * im) / FS) * gains).max(axis=1)

    ra, rb = peaks_of(fa), peaks_of(fb)
    cut = fb.cut_db > 1e-9
    check("caso de prueba: con la regla de antes alguna virtual pasa theta", np.any(ra > THETA), f"(r max {ra.max():.2f})")
    check("regla B: baja g_l solo donde r > theta, y lo deja igual en el resto",
          np.array_equal(cut, ra > THETA) and np.array_equal(fb.g[~cut], fa.g[~cut]),
          f"(bajadas: virtuales {[int(v) for v in np.flatnonzero(cut) + 1]}, {np.round(fb.cut_db[cut], 1).tolist()} dB)")
    check("regla B: picos por etapa de la trama cuantizada <= theta", rb.max() <= THETA + 1e-3, f"(max {rb.max():.4f})")
    ra_, rb_ = [M.run_fft2d(*unpack_words(fr.words), *MASKS) for fr in (fa, fb)]
    sat_a = ra_[1].total_sat + ra_[2].total_sat
    sat_b = rb_[1].total_sat + rb_[2].total_sat
    check("fft2d bit a bit con 801 / 384: satura con la regla de antes y no con la B", sat_a > 0 and sat_b == 0,
          f"(saturaciones {sat_a} -> {sat_b})")


if __name__ == "__main__":
    sys.exit(_selftest())
