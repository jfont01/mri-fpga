"""Baja un subconjunto de un .tar.xz de fastMRI en streaming, con cupos por contraste.

Lee el tar de stdin (curl), y por cada .h5:
  - si su contraste (AXT2, AXFLAIR, AXT1*) todavia tiene cupo, lo extrae a un temporal,
    lee el header y lo guarda solo si tiene >= MIN_COILS bobinas (si no, lo borra);
  - si no tiene cupo, lo saltea (los bytes igual pasan por el stream).
Corta cuando se llenan los cupos o cuando ya leyo MAX_GB del stream. Al salir se cierra
el pipe y curl deja de bajar. Escribe/actualiza manifest.csv en el directorio de salida.

uso: curl -s URL | python3 -I fetch_fastmri_subset.py OUT_DIR MIN_COILS MAX_GB T2=8,FLAIR=8,T1=9
"""
import csv, os, re, sys, tarfile, time
import h5py

out, min_coils, max_gb, quota_s = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), sys.argv[4]
quota = {k: int(v) for k, v in (kv.split("=") for kv in quota_s.split(","))}
os.makedirs(out, exist_ok=True)
man = os.path.join(out, "manifest.csv")
have = {}
if os.path.exists(man):
    with open(man) as f:
        for r in csv.DictReader(f):
            have[r["file"]] = r
            if r["kept"] == "1":
                quota[r["group"]] -= 1
fields = ["file", "group", "acq", "coils", "slices", "ro", "pe", "system", "field_T", "kept"]

def group_of(name):
    m = re.search(r"file_brain_AX([A-Z0-9]+)_", name)
    if not m:
        return None
    c = m.group(1)
    return "T2" if c == "T2" else "FLAIR" if c == "FLAIR" else "T1" if c.startswith("T1") else None

def tag(xml, t):
    m = re.search(rf"<{t}>(.*?)</{t}>", xml, re.S)
    return m.group(1).strip() if m else "?"

t0, nbytes = time.time(), 0
with open(man, "a", newline="") as fman:
    w = csv.DictWriter(fman, fieldnames=fields)
    if os.path.getsize(man) == 0:
        w.writeheader()
    with tarfile.open(fileobj=sys.stdin.buffer, mode="r|xz") as tf:
        for m in tf:
            nbytes += m.size
            if not (m.isfile() and m.name.endswith(".h5")):
                continue
            base = os.path.basename(m.name)
            g = group_of(base)
            if base in have or g is None or quota.get(g, 0) <= 0:
                pass
            else:
                m.name = base + ".part"                      # plano, sin subdirectorios
                tf.extract(m, out, filter="data")
                tmp = os.path.join(out, base + ".part")
                with h5py.File(tmp, "r") as h:
                    sl, nc, ro, pe = h["kspace"].shape
                    xml = h["ismrmrd_header"][()].decode()
                    acq = h.attrs.get("acquisition", "?")
                keep = nc >= min_coils
                if keep:
                    os.replace(tmp, os.path.join(out, base))
                    quota[g] -= 1
                else:
                    os.remove(tmp)
                w.writerow(dict(file=base, group=g, acq=acq, coils=nc, slices=sl, ro=ro, pe=pe,
                                system=tag(xml, "systemModel"), field_T=tag(xml, "systemFieldStrength_T"), kept=int(keep)))
                fman.flush()
                print(f"{time.time() - t0:7.0f} s {nbytes / 2**30:6.1f} GiB  {'GUARDO' if keep else 'descarta'} {base} "
                      f"({nc} bobinas, {ro}x{pe}, {tag(xml, 'systemModel')})  cupos {quota}", flush=True)
            if all(v <= 0 for v in quota.values()):
                print("cupos llenos"); break
            if nbytes > max_gb * 2**30:
                print(f"tope de {max_gb} GiB leidos"); break
print(f"fin: {nbytes / 2**30:.1f} GiB leidos en {time.time() - t0:.0f} s; cupos que faltan {quota}")
