#!/usr/bin/env python3
"""
fastmri_io.py -- lectura de los .h5 multibobina de fastMRI (brain / knee).

Cada archivo es un estudio: `kspace` (cortes, bobinas, RO, PE) en complex64,
centrado (DC en RO//2, PE//2), `reconstruction_rss` (cortes, ny, nx) en float32
y `ismrmrd_header` (XML de ISMRMRD). fastMRI no trae mapas de sensibilidad.

Los datos viven en datasets/fastmri/ (fuera del versionado: ver
doc/datasets_reales.md sec. 9). Este modulo solo lee; el preprocesamiento esta en
fastmri_prep.py.

Uso:
    python3 model/fastmri_io.py datasets/fastmri/brain_multicoil_val      # resumen de cada archivo
"""
from __future__ import annotations

import csv
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Header:
    """Lo que usamos del header ISMRMRD de un archivo."""
    name: str
    acquisition: str
    slices: int
    coils: int
    ro: int                 # muestras de readout del k-space guardado (con sobremuestreo)
    pe: int                 # columnas de phase-encode del k-space guardado (con el relleno de fastMRI)
    fov_ro_mm: float        # FOV codificado (encodedSpace)
    fov_pe_mm: float
    recon_ro: int           # matriz de la reconstruccion de fastMRI (reconSpace)
    recon_pe: int
    recon_fov_ro_mm: float
    pe_min: int             # encoding_limits.kspace_encoding_step_1
    pe_max: int
    pe_center: int
    system: str
    field_t: float

    @property
    def ro_oversampling(self) -> float:
        """FOV codificado / FOV de la reconstruccion en RO (2 en brain y knee)."""
        return self.fov_ro_mm / self.recon_fov_ro_mm

    @property
    def pe_measured(self) -> int:
        """Lineas de PE realmente medidas (el resto son ceros que puso fastMRI)."""
        return self.pe_max - self.pe_min + 1


def _tag(xml: str, path: str) -> str:
    m = re.search(path, xml, re.S)
    if not m:
        raise ValueError(f"header ISMRMRD sin {path!r}")
    return m.group(1).strip()


def _section(xml: str, name: str) -> str:
    return _tag(xml, rf"<{name}>(.*?)</{name}>")


def read_header(path: str | Path) -> Header:
    import h5py
    path = Path(path)
    with h5py.File(path, "r") as h:
        sl, nc, ro, pe = h["kspace"].shape
        xml = h["ismrmrd_header"][()]
        xml = xml.decode() if isinstance(xml, bytes) else str(xml)
        acq = str(h.attrs.get("acquisition", "?"))
    enc, rec = _section(xml, "encodedSpace"), _section(xml, "reconSpace")
    lim = _section(xml, "kspace_encoding_step_1")
    return Header(
        name=path.stem, acquisition=acq, slices=sl, coils=nc, ro=ro, pe=pe,
        fov_ro_mm=float(_tag(enc, r"<fieldOfView_mm>.*?<x>([\d.]+)</x>")),
        fov_pe_mm=float(_tag(enc, r"<fieldOfView_mm>.*?<y>([\d.]+)</y>")),
        recon_ro=int(_tag(rec, r"<matrixSize>.*?<x>(\d+)</x>")),
        recon_pe=int(_tag(rec, r"<matrixSize>.*?<y>(\d+)</y>")),
        recon_fov_ro_mm=float(_tag(rec, r"<fieldOfView_mm>.*?<x>([\d.]+)</x>")),
        pe_min=int(_tag(lim, r"<minimum>(\d+)</minimum>")),
        pe_max=int(_tag(lim, r"<maximum>(\d+)</maximum>")),
        pe_center=int(_tag(lim, r"<center>(\d+)</center>")),
        system=_tag(xml, r"<systemModel>(.*?)</systemModel>"),
        field_t=float(_tag(xml, r"<systemFieldStrength_T>([\d.]+)</systemFieldStrength_T>")),
    )


def read_slice(path: str | Path, s: int) -> np.ndarray:
    """k-space de un corte: (bobinas, RO, PE) en complex128, centrado."""
    import h5py
    with h5py.File(path, "r") as h:
        return h["kspace"][s].astype(np.complex128)


def read_reference(path: str | Path, s: int) -> np.ndarray:
    """reconstruction_rss de fastMRI para un corte (ya recortada al FOV de interes)."""
    import h5py
    with h5py.File(path, "r") as h:
        return np.asarray(h["reconstruction_rss"][s])


def list_files(data_dir: str | Path, only_kept: bool = True) -> list[Path]:
    """
    Archivos .h5 de una carpeta. Si hay manifest.csv (lo escribe fastmri_fetch.py),
    se usan sus filas con kept = 1, en su orden; si no, todos los .h5 ordenados.
    """
    d = Path(data_dir)
    man = d / "manifest.csv"
    if man.exists():
        with man.open() as f:
            rows = list(csv.DictReader(f))
        names = [r["file"] for r in rows if (r.get("kept") == "1" or not only_kept)]
        return [d / n for n in names if (d / n).exists()]
    return sorted(d.glob("*.h5"))


def _main() -> int:
    if len(sys.argv) < 2:
        print(__doc__)
        return 1
    files = list_files(sys.argv[1])
    print(f"{len(files)} archivos")
    for f in files:
        h = read_header(f)
        print(f"  {h.name:34s} {h.acquisition:9s} {h.coils:2d} bob {h.slices:2d} cortes "
              f"{h.ro}x{h.pe} (PE medido {h.pe_measured}, RO x{h.ro_oversampling:.1f}) "
              f"FOV {h.fov_ro_mm:.0f}x{h.fov_pe_mm:.0f} mm  {h.system} {h.field_t:.1f} T")
    return 0


if __name__ == "__main__":
    sys.exit(_main())
