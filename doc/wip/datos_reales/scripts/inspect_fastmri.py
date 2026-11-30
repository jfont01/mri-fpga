"""Resumen de archivos .h5 de fastMRI: forma del k-space, header ISMRMRD y escalas."""
import sys, re
import h5py, numpy as np
def tag(xml, path):
    m = re.search(path, xml, re.S)
    return m.group(1).strip() if m else "?"
for f in sys.argv[1:]:
    with h5py.File(f, "r") as h:
        k = h["kspace"]; xml = h["ismrmrd_header"][()].decode()
        enc = re.search(r"<encodedSpace>(.*?)</encodedSpace>", xml, re.S).group(1)
        rec = re.search(r"<reconSpace>(.*?)</reconSpace>", xml, re.S).group(1)
        def mx(s, t): return [tag(s, rf"<matrixSize>.*?<{a}>(\d+)</{a}>") for a in ("x", "y", "z")] if t == "m" else \
                              [tag(s, rf"<fieldOfView_mm>.*?<{a}>([\d.]+)</{a}>") for a in ("x", "y", "z")]
        lim = re.search(r"<kspace_encoding_step_1>(.*?)</kspace_encoding_step_1>", xml, re.S).group(1)
        lim = {a: tag(lim, rf"<{a}>(\d+)</{a}>") for a in ("minimum", "maximum", "center")}
        sl = k[k.shape[0] // 2]                                   # corte del medio
        mag = np.abs(sl)
        print(f"{f.split('/')[-1]}: kspace {k.shape} {k.dtype}; attrs {dict(h.attrs)}")
        print(f"   encoded {mx(enc,'m')} FOV {mx(enc,'f')} mm | recon {mx(rec,'m')} FOV {mx(rec,'f')} mm | PE lim {lim}")
        print(f"   sistema: {tag(xml, r'<systemModel>(.*?)</systemModel>')} {tag(xml, r'<systemFieldStrength_T>(.*?)</systemFieldStrength_T>')} T, "
              f"bobinas {tag(xml, r'<receiverChannels>(\d+)</receiverChannels>')}; |k| corte medio: max {mag.max():.3e}, mediana {np.median(mag):.3e}, "
              f"columnas PE en cero: {int((mag.reshape(-1, mag.shape[-1]).max(0) == 0).sum())} de {mag.shape[-1]}")
