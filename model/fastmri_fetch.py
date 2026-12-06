#!/usr/bin/env python3
"""
fastmri_fetch.py -- baja un subconjunto de un .tar.xz de fastMRI en streaming.

No hace falta bajar un batch entero (~90 GB): el tar se lee de stdin a medida que llega
(curl), y por cada .h5:
  - si su contraste (T2, FLAIR, T1*) todavia tiene cupo, lo extrae a un temporal, lee el
    header y lo guarda solo si tiene >= MIN_COILS bobinas (si no, lo borra);
  - si no tiene cupo, lo saltea (los bytes igual pasan por el stream).
Corta cuando se llenan los cupos o cuando leyo MAX_GB; al salir se cierra el pipe y curl
deja de bajar. Escribe / continua manifest.csv en la carpeta de salida (lo usa
fastmri_io.list_files) y saltea lo que ya esta, asi que se puede reanudar. Como el tar
trae los archivos siempre en el mismo orden, con los mismos cupos sale la misma seleccion.

Los links firmados de fastMRI (mail de NYU, vencen a los 90 dias) NO van al repo: guardarlos
fuera, p. ej. ~/fastmri_links/<batch>.txt con chmod 600. Los .h5 son datos no confiables:
se extraen con el filtro 'data' de tarfile (nada fuera de la carpeta destino) y conviene
correr con python3 -I.

Uso (desde la raiz del repo, con el venv):
    curl -s "$(cat ~/fastmri_links/brain_multicoil_val_batch_0.txt)" \\
      | python3 -I model/fastmri_fetch.py datasets/fastmri/brain_multicoil_val --min-coils 8 \\
          --max-gb 80 --quota T2=8,FLAIR=8,T1=9
"""
from __future__ import annotations

import argparse
import csv
import os
import re
import sys
import tarfile
import time

FIELDS = ["file", "group", "acq", "coils", "slices", "ro", "pe", "system", "field_T", "kept"]


def group_of(name: str) -> str | None:
    m = re.search(r"file_(?:brain|knee)_(?:AX|COR|SAG)?([A-Z0-9]+)_", name)
    if not m:
        return None
    c = m.group(1)
    return "T2" if c.startswith("T2") else "FLAIR" if c.startswith("FLAIR") else "T1" if c.startswith("T1") else c


def _tag(xml: str, t: str) -> str:
    m = re.search(rf"<{t}>(.*?)</{t}>", xml, re.S)
    return m.group(1).strip() if m else "?"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out_dir")
    ap.add_argument("--min-coils", type=int, default=8)
    ap.add_argument("--max-gb", type=float, default=80.0)
    ap.add_argument("--quota", default="T2=8,FLAIR=8,T1=9", help="cupos por contraste, p. ej. T2=8,FLAIR=8,T1=9")
    a = ap.parse_args()
    import h5py

    quota = {k: int(v) for k, v in (kv.split("=") for kv in a.quota.split(","))}
    os.makedirs(a.out_dir, exist_ok=True)
    man = os.path.join(a.out_dir, "manifest.csv")
    have = {}
    if os.path.exists(man):
        with open(man) as f:
            for r in csv.DictReader(f):
                have[r["file"]] = r
                if r["kept"] == "1" and r["group"] in quota:
                    quota[r["group"]] -= 1
    t0, nbytes = time.time(), 0
    with open(man, "a", newline="") as fman:
        w = csv.DictWriter(fman, fieldnames=FIELDS)
        if os.path.getsize(man) == 0:
            w.writeheader()
        with tarfile.open(fileobj=sys.stdin.buffer, mode="r|xz") as tf:
            for m in tf:
                nbytes += m.size
                if m.isfile() and m.name.endswith(".h5"):
                    base = os.path.basename(m.name)
                    g = group_of(base)
                    if base not in have and g is not None and quota.get(g, 0) > 0:
                        m.name = base + ".part"                       # plano, sin subcarpetas
                        tf.extract(m, a.out_dir, filter="data")
                        tmp = os.path.join(a.out_dir, base + ".part")
                        with h5py.File(tmp, "r") as h:
                            sl, nc, ro, pe = h["kspace"].shape
                            xml = h["ismrmrd_header"][()]
                            xml = xml.decode() if isinstance(xml, bytes) else str(xml)
                            acq = str(h.attrs.get("acquisition", "?"))
                        keep = nc >= a.min_coils
                        if keep:
                            os.replace(tmp, os.path.join(a.out_dir, base))
                            quota[g] -= 1
                        else:
                            os.remove(tmp)
                        w.writerow(dict(file=base, group=g, acq=acq, coils=nc, slices=sl, ro=ro, pe=pe,
                                        system=_tag(xml, "systemModel"), field_T=_tag(xml, "systemFieldStrength_T"),
                                        kept=int(keep)))
                        fman.flush()
                        print(f"{time.time() - t0:7.0f} s {nbytes / 2**30:6.1f} GiB  {'GUARDO' if keep else 'descarta'} "
                              f"{base} ({nc} bobinas, {ro}x{pe})  cupos {quota}", flush=True)
                if all(v <= 0 for v in quota.values()):
                    print("cupos llenos")
                    break
                if nbytes > a.max_gb * 2**30:
                    print(f"tope de {a.max_gb} GiB leidos")
                    break
    print(f"fin: {nbytes / 2**30:.1f} GiB leidos en {time.time() - t0:.0f} s; cupos que faltan {quota}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
