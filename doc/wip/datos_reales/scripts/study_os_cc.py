"""Corte real de fastMRI: sobremuestreo del readout (opcion a contra b) y compresion a 8 bobinas."""
import sys, numpy as np, h5py
f = sys.argv[1]
with h5py.File(f, "r") as h:
    K = h["kspace"][h["kspace"].shape[0] // 2].astype(np.complex128)     # (L, RO, PE) corte del medio
L, RO, PE = K.shape
ift = lambda k: np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(k, axes=(-2, -1)), norm="ortho", axes=(-2, -1)), axes=(-2, -1))
ft = lambda x: np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(x, axes=(-2, -1)), norm="ortho", axes=(-2, -1)), axes=(-2, -1))
I = ift(K)                                                                 # imagen compleja por bobina (ortho: sigma_img = sigma_k)
rss = np.sqrt((np.abs(I) ** 2).sum(0))
q = RO // 4
band = np.r_[8:q - 8, RO - q + 8:RO - 8]                                    # cuartos externos del RO, con margen
e_in = (rss[q:RO - q] ** 2).sum() / (rss ** 2).sum()
print(f"{f.split('/')[-1]}: L={L}, RO={RO}, PE={PE}")
print(f"(a) energia de la imagen (RSS) en la mitad central del RO: {100 * e_in:.2f} %  -> el resto es aire")
noise = I[:, band, :].reshape(L, -1)                                       # solo ruido
sig = noise.std(axis=1) / np.sqrt(2)                                       # sigma por componente
print(f"    sigma por bobina (por componente, ortho): {sig.min():.3e} .. {sig.max():.3e}; media de la banda {abs(noise.mean()):.1e} (deberia ~0)")
peak = np.abs(K).max(axis=(1, 2))
g = 0.9 / peak
sl = sig * g * 2 ** 15
print(f"    sigma en LSB de Q1.15 tras normalizar cada bobina a 0,9: {sl.min():.2f} .. {sl.max():.2f} LSB (la que decide: la de pico mayor -> {sl[np.argmax(peak)]:.2f})")
# (b) recortar el sobremuestreo: imagen central RO/2 -> k-space ortho
Kc = ft(I[:, q:RO - q, :])
peak_c = np.abs(Kc).max(axis=(1, 2)); sl_c = sig * (0.9 / peak_c) * 2 ** 15
print(f"(b) recortando el RO a {RO // 2}: pico x{(peak_c / peak).mean():.3f}, sigma igual -> sigma en LSB x{(sl_c / sl).mean():.3f} ({sl_c.min():.2f} .. {sl_c.max():.2f} LSB)")
# zero-padding 768 -> 1024 en RO y 396 -> 1024 en PE: no cambia sigma_k ni el pico
Kp = np.zeros((L, 1024, 1024), complex); r0, p0 = (1024 - RO) // 2, (1024 - PE) // 2
Kp[:, r0:r0 + RO, p0:p0 + PE] = K
print(f"    zero-padding a 1024 x 1024: pico igual ({np.allclose(np.abs(Kp).max(axis=(1, 2)), peak)}), las muestras nuevas son 0")
# (3) blanqueo + SVD a 8
Psi = noise @ noise.conj().T / noise.shape[1]
W = np.linalg.inv(np.linalg.cholesky(Psi))
corr = np.abs(Psi) / np.sqrt(np.outer(np.diag(Psi).real, np.diag(Psi).real))
print(f"(3) correlacion de ruido entre bobinas: max fuera de la diagonal {np.max(corr - np.eye(L)):.2f}")
Kw = np.einsum("ij,jrp->irp", W, K)
U, s, Vh = np.linalg.svd(Kw.reshape(L, -1), full_matrices=False)
cum = np.cumsum(s ** 2) / np.sum(s ** 2)
print(f"    energia retenida (blanqueado) con 4/6/8/10/12 virtuales: " + " / ".join(f"{100 * cum[k - 1]:.2f} %" for k in (4, 6, 8, 10, 12)))
P = U[:, :8].conj().T
nw = W @ noise; n8 = P @ nw
C8 = n8 @ n8.conj().T / n8.shape[1]
print(f"    ruido de las 8 virtuales (blanqueado: cov = I): max |cov - I| = {np.abs(C8 - np.eye(8)).max():.3f} (estimado con {n8.shape[1]} muestras)")
K8 = np.einsum("ij,jrp->irp", P, Kw); pk8 = np.abs(K8).max(axis=(1, 2)); sl8 = (1 / np.sqrt(2)) * 0.9 / pk8 * 2 ** 15
print(f"    sigma en LSB de las 8 virtuales (cada una a 0,9): {np.array2string(sl8, precision=2)}; recortando el RO: x~{(sl_c / sl).mean():.2f}")
I8 = ift(np.einsum("ij,jrp->irp", P, Kw)); rss8 = np.sqrt((np.abs(I8) ** 2).sum(0)); rssw = np.sqrt((np.abs(ift(Kw)) ** 2).sum(0))
m = rssw > 0.1 * rssw.max()
print(f"    RSS con 8 virtuales contra las {L} blanqueadas, adentro del objeto: error relativo rms {np.sqrt(np.mean((rss8[m] - rssw[m]) ** 2) / np.mean(rssw[m] ** 2)):.3f}")
