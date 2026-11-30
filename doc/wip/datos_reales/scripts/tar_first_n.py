"""Extrae los primeros N .h5 de un .tar.xz que llega por stdin (streaming) y sale.
Al salir se cierra el pipe y curl corta la descarga: se baja solo lo necesario.
uso: curl -s URL | python3 -I tar_first_n.py N DIR_SALIDA"""
import sys, tarfile
n, out = int(sys.argv[1]), sys.argv[2]
k = 0
with tarfile.open(fileobj=sys.stdin.buffer, mode="r|xz") as tf:
    for m in tf:
        if m.isfile() and m.name.endswith(".h5"):
            tf.extract(m, out, filter="data")      # filtro 'data': sin rutas absolutas ni '..'
            k += 1
            print(f"{k:3d} {m.name} {m.size / 2**20:.0f} MiB", flush=True)
            if k >= n:
                break
print(f"listo: {k} archivos")
