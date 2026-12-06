#!/usr/bin/env python3
"""
s7_cruce_cpp.py -- cruce del modelo C++ de corner_turn (vectores de run_regression_sim) contra el
pipeline de s6_corner_turn.py, ciclo a ciclo, en las 4 salidas (o_valid, o_last, o_err, o_data).

Uso: python3 s7_cruce_cpp.py --mod <clon>/modules/corner_turn   (despues de run_regression_sim)
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from s6_corner_turn import CornerTurn          # noqa: E402

CASES = ["a_16x8", "b_16x8", "bs_16x8", "a_16x8_k0max", "a_32x8_rd1", "a_8x16_rd3", "bs_32x8_k2",
         "rst_16x8", "rst_16x8_trig", "err_16x8", "err_64x32", "nb18_16x8", "nb8_32x16", "a_64x32_rd8"]


def rd(p: Path):
    return [int(x) for x in p.read_text().split()]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mod", type=Path, required=True)
    a = ap.parse_args()
    js = json.loads((a.mod / "testbench" / "corner_turn_tb_regression.json").read_text())
    cfg = {c["name"]: c for c in js["cases"]}
    bad = 0
    for name in CASES:
        c = cfg[name]
        vec = a.mod / "build" / name / "simulation" / "vectors"
        ins = {s: rd(vec / "stimuli" / "in_ports" / f"{s}.dat") for s in ("i_rst", "i_valid", "i_data")}
        exp = {s: rd(vec / "expected" / "out_ports" / f"{s}.dat") for s in ("o_valid", "o_last", "o_err", "o_data")}
        ct = CornerTurn(c.get("N1", 1024), c.get("N2", 512), c.get("ADDR_MODE", 0), c.get("K0", 0), c.get("RD_LAT", 8))
        n = len(ins["i_valid"])
        diff = 0
        for k in range(n):
            ct.step(bool(ins["i_valid"][k]), ins["i_data"][k], rst=bool(ins["i_rst"][k]))
            got = (int(ct.o_valid), int(ct.o_last), int(ct.o_err), ct.o_data)
            ref = (exp["o_valid"][k], exp["o_last"][k], exp["o_err"][k], exp["o_data"][k])
            if got != ref:
                diff += 1
        ok = diff == 0
        bad += 0 if ok else 1
        print(f"  [{'OK ' if ok else 'MAL'}] {name}: {n} ciclos, {diff} distintos (Python s6 contra C++)")
    print("== OK" if bad == 0 else "== FALLA")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
