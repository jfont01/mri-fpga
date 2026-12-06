#!/usr/bin/env python3
"""
corner_turn_theory.py -- teoria del modulo corner_turn (modules/corner_turn), antes del C++ y
del RTL. (Es el s6_corner_turn.py del estudio de la FFT 2D, mas el cruce contra los vectores
del C++.)

Es el modelo de referencia "en papel" de lo que se implementa: el mismo pipeline, ciclo
a ciclo, en Python puro (lento: solo tamanos chicos). Comprueba:

  1. Generador por tabla: W_j(s) bit i = s[SRC_j[i]] ^ X_j[i] (j = fase de la bobina,
     mod PERIOD) es exactamente Q^j (Q = la transpuesta de la opcion A o B de s2), y su
     periodo es el de s2 (A: 19 = nb / gcd(n1b, nb); B: 4; B + fftshift: 8).
  2. Margenes con el pipeline del RTL (un registro de direccion en cada puerto, lectura
     read-first), disparo en la muestra K0 de la ULTIMA fila y ultima fila contigua:
       RAW (lee algo ya escrito), por muestra de la ultima fila con slot c:
         A:  c*(N2 - 1) + N2 + K0                     >= N2 + K0 >= 2 siempre
         B:  x*N2 + N2 + K0 - br(x ^ f)  (slot = br(x ^ f))    puede ser < 1 si N1 >= 4*N2
       WAR (no pisa algo sin leer): N1 - 1 - K0 (= adelanto; 0 -> mismo ciclo, read-first)
     Se comparan las formulas con el calculo directo de los flancos y se barre en que
     tamanos la opcion B necesita K0 > 0.
  3. Simulacion ciclo a ciclo del pipeline del RTL (chico: 16x8, 32x8, 8x16, 64x32, 32x16)
     con varias bobinas encadenadas, huecos al azar entre filas, K0 en {0, medio, N1 - 1},
     RD_LAT en {1, 3}, modos A / B / B + fftshift, i_rst en el medio:
       - la salida de la bobina j en la posicion s es la entrada de la bobina j en Q(s);
       - o_valid llega RD_LAT + 2 ciclos despues de la muestra de disparo (convencion de la
         FFT: entrada antes del flanco c, salida despues del flanco c + LAT);
       - sin huecos: el lector no tiene burbujas entre bobinas;
       - o_err nunca se prende;
       - con un hueco ADENTRO de la ultima fila mayor que el margen, o_err se prende
         exactamente en los ciclos en que se lee un dato viejo (ni uno mas ni uno menos).

  4. (con --vectors <modules/corner_turn>, despues de run_regression_sim) el modelo C++, ciclo
     a ciclo en las 4 salidas, contra este pipeline, en los casos chicos del JSON.

Uso: python3 model/corner_turn_theory.py [--vectors modules/corner_turn]   (0 si todo da)
"""
from __future__ import annotations

import math
import sys

import numpy as np

FAILS: list[str] = []


def check(tag: str, cond: bool, extra: str = "") -> None:
    print(f"  [{'OK ' if cond else 'MAL'}] {tag} {extra}")
    if not cond:
        FAILS.append(tag)


def br(v: int, nbits: int) -> int:
    out = 0
    for i in range(nbits):
        out |= ((v >> i) & 1) << (nbits - 1 - i)
    return out


# ----------------------------------------------------------------- 1. tablas
class Tables:
    """W_j(s): bit i = s[src[j][i]] ^ x[j][i]. W_0 = identidad, W_{j+1} = W_j o Q."""

    def __init__(self, n1: int, n2: int, mode: int):
        self.n1, self.n2, self.mode = n1, n2, mode
        self.n1b, self.n2b = n1.bit_length() - 1, n2.bit_length() - 1
        self.nb = self.n1b + self.n2b
        self.T = n1 * n2
        # Q como permutacion de bits + XOR: bit i de Q(s) = s[qsrc[i]] ^ qx[i]
        if mode == 0:     # A: s = c*N2 + k -> t = k*N1 + c
            qsrc = [i + self.n2b if i < self.n1b else i - self.n1b for i in range(self.nb)]
            qx = [0] * self.nb
        else:             # B: s = x*N2 + k -> t = k*N1 + br(x ^ f)
            f = (n1 // 2) if mode == 2 else 0
            qsrc = [self.n2b + self.n1b - 1 - i if i < self.n1b else i - self.n1b for i in range(self.nb)]
            qx = [((f >> (self.n1b - 1 - i)) & 1) if i < self.n1b else 0 for i in range(self.nb)]
        self.qsrc, self.qx = qsrc, qx
        src = [list(range(self.nb))]
        xx = [[0] * self.nb]
        for _ in range(4 * self.nb + 8):
            s0, x0 = src[-1], xx[-1]
            src.append([qsrc[s0[i]] for i in range(self.nb)])
            xx.append([x0[i] ^ qx[s0[i]] for i in range(self.nb)])
            if src[-1] == list(range(self.nb)) and not any(xx[-1]):
                break
        self.period = len(src) - 1
        self.src, self.x = src[:-1], xx[:-1]

    def w(self, j: int, s):
        """Direccion fisica de la posicion s (escalar o vector) con la fase j."""
        j %= self.period
        s = np.asarray(s, dtype=np.int64)
        out = np.zeros_like(s)
        for i in range(self.nb):
            out |= (((s >> self.src[j][i]) & 1) ^ self.x[j][i]) << i
        return out

    def q(self, s):
        s = np.asarray(s, dtype=np.int64)
        out = np.zeros_like(s)
        for i in range(self.nb):
            out |= (((s >> self.qsrc[i]) & 1) ^ self.qx[i]) << i
        return out

    def q_def(self):
        """Q por definicion (como s2): para comparar."""
        s = np.arange(self.T, dtype=np.int64)
        a, k = s // self.n2, s % self.n2
        if self.mode == 0:
            return k * self.n1 + a
        f = (self.n1 // 2) if self.mode == 2 else 0
        return k * self.n1 + np.array([br(int(v) ^ f, self.n1b) for v in a], dtype=np.int64)


def part1() -> None:
    print("1) Generador por tabla == Q^j, y periodos")
    for (n1, n2) in ((1024, 512), (64, 32), (16, 8), (32, 8), (8, 16), (32, 16), (4, 2)):
        for mode in (0, 1, 2):
            tb = Tables(n1, n2, mode)
            s = np.arange(tb.T, dtype=np.int64)
            q = tb.q_def()
            ok_q = np.array_equal(tb.q(s), q)
            ref = s.copy()                       # W_0
            ok_w = True
            for j in range(2 * tb.period + 1):
                ok_w &= bool(np.array_equal(tb.w(j, s), ref))
                ref = ref[q]                      # W_{j+1}(s) = W_j(Q(s))
            # periodo esperado
            if mode == 0:
                exp = tb.nb // math.gcd(tb.n1b, tb.nb)
            else:
                exp = None
            tag = f"{n1}x{n2} modo {mode}: tabla == Q^j ({2 * tb.period + 1} fases), periodo {tb.period}"
            check(tag, ok_q and ok_w and (exp is None or exp == tb.period),
                  "" if exp is None else f"(nb/gcd = {exp})")
    t = Tables(1024, 512, 0), Tables(1024, 512, 1), Tables(1024, 512, 2)
    check("1024x512: periodos 19 / 4 / 8", (t[0].period, t[1].period, t[2].period) == (19, 4, 8))


# --------------------------------------------------------------- 2. margenes
def margins(n1: int, n2: int, mode: int, k0: int):
    """RAW por slot de la ultima fila y WAR, calculados por flancos (sin formula):
    entrada de la ultima fila contigua desde el ciclo 0 (slot c en el ciclo c),
    disparo en el ciclo k0, lector en la posicion s en el ciclo k0 + 1 + s; cada puerto
    llega a la memoria un flanco despues (registro de direccion). Escritor de la bobina
    siguiente: posicion s' en el ciclo n1 + s' (lo antes posible)."""
    tb = Tables(n1, n2, mode)
    s = np.arange(tb.T, dtype=np.int64)
    t = tb.q(s)
    last = (t // n1) == n2 - 1
    slot = t % n1
    wr_edge = slot + 1                      # escritura del slot c de la ultima fila
    rd_edge = k0 + 1 + s + 1                # lectura de la posicion s
    raw = (rd_edge - wr_edge)[last]         # >= 1: se lee despues de escrito
    war = int(((n1 + s + 1) - rd_edge).min())   # >= 0: se escribe en el mismo flanco o despues
    return raw, slot[last], s[last], war


def part2() -> None:
    print("\n2) Margenes RAW / WAR con el pipeline del RTL (ultima fila contigua)")
    for (n1, n2) in ((1024, 512), (64, 32), (32, 8)):
        for mode in (0, 1, 2):
            for k0 in (0, n1 // 2, n1 - 1):
                raw, slot, s, war = margins(n1, n2, mode, k0)
                if mode == 0:
                    c = slot
                    f_raw = c * (n2 - 1) + n2 + k0
                else:
                    x = s // n2
                    f_raw = x * n2 + n2 + k0 - slot
                ok = np.array_equal(raw, f_raw) and war == n1 - 1 - k0
                check(f"{n1}x{n2} modo {mode} K0 = {k0}: formulas == flancos (RAW min {raw.min()}, WAR {war})", ok)
    raw, _, _, war = margins(1024, 512, 0, 0)
    check("1024x512, A, K0 = 0: RAW min = N2 = 512 y WAR = N1 - 1 = 1023", raw.min() == 512 and war == 1023)
    raw, _, _, war = margins(1024, 512, 1, 0)
    check("1024x512, B, K0 = 0: RAW min >= 1", raw.min() >= 1, f"(min {raw.min()})")
    raw, _, _, war = margins(1024, 512, 2, 0)
    check("1024x512, B + fftshift, K0 = 0: RAW min >= 1", raw.min() >= 1, f"(min {raw.min()})")
    # barrido de tamanos: donde B necesita K0 > 0
    print("   barrido: K0 minimo para RAW >= 1 con la opcion B (A siempre anda con K0 = 0)")
    bad = []
    for lb1 in range(1, 11):
        for lb2 in range(1, 10):
            n1, n2 = 1 << lb1, 1 << lb2
            for mode in (1, 2):
                raw0, _, _, _ = margins(n1, n2, mode, 0)
                need = max(0, 1 - int(raw0.min()))
                if need:
                    bad.append((n1, n2, mode, need))
                if mode == 1 and need and n1 < 4 * n2:
                    FAILS.append(f"B necesita K0 = {need} con {n1}x{n2} (N1 <= 4 N2)")
    worst = sorted(bad, key=lambda b: b[0] / b[1])
    print(f"     {len(bad)} combinaciones (de 2 x 90) necesitan K0 > 0; todas con N1 >= 4 N2: "
          f"{all(b[0] >= 4 * b[1] for b in bad if b[2] == 1)} (modo 1). Peor x = 1: br(1) = N1/2, "
          f"margen 2 N2 + K0 - N1/2")
    for b in worst[:3] + worst[-3:]:
        print(f"       {b[0]}x{b[1]} modo {b[2]}: K0 >= {b[3]}")
    check("con N1 < 4 N2 la opcion B anda con K0 = 0 (modo 1)",
          all(b[0] >= 4 * b[1] for b in bad if b[2] == 1))


# ---------------------------------------------------- 3. pipeline ciclo a ciclo
class CornerTurn:
    """El pipeline del RTL, ciclo a ciclo (calcula el estado siguiente desde el actual)."""

    def __init__(self, n1: int, n2: int, mode: int, k0: int, rd_lat: int):
        self.tb = Tables(n1, n2, mode)
        self.n1, self.n2, self.T, self.k0, self.rd_lat = n1, n2, n1 * n2, k0, rd_lat
        self.trig = (n2 - 1) * n1 + k0
        self.mem = np.full((self.T // 2, 2), -1, dtype=np.int64)    # medias palabras
        self.rst()

    def rst(self) -> None:
        # reset sincronico: contadores, fases y valids (los datos no)
        self.w_cnt = self.w_ph = 0
        self.r_act = False
        self.r_cnt = self.r_ph = 0
        self.same = False
        self.we = False
        self.rv = False
        self.v = [False] * (self.rd_lat + 1)          # v[k]: valid de la etapa k (1..RD_LAT)
        self.o_valid = self.o_last = self.o_err = False
        # datos (y el bit "ultima" que viaja con ellos): valores iniciales, el reset no los toca
        if not hasattr(self, "wa"):
            self.wa = self.wh = self.wd = 0
            self.ra = self.rh = 0
            self.rlast = False
            self.d = [0] * (self.rd_lat + 1)
            self.h = [0] * (self.rd_lat + 1)
            self.lst = [False] * (self.rd_lat + 1)
            self.o_data = 0

    def step(self, iv: bool, idata: int, rst: bool = False) -> None:
        T = self.T
        # ---- memoria (flanco): primero la lectura (read-first), despues la escritura
        n_d, n_h, n_v, n_l = list(self.d), list(self.h), list(self.v), list(self.lst)
        if self.rv:
            n_d[1] = self.mem[self.ra].copy()
            n_h[1] = self.rh
            n_l[1] = self.rlast
        n_v[1] = self.rv
        if self.we:
            self.mem[self.wa, self.wh] = self.wd
        for k in range(2, self.rd_lat + 1):
            n_v[k] = self.v[k - 1]
            if self.v[k - 1]:
                n_d[k], n_h[k], n_l[k] = self.d[k - 1], self.h[k - 1], self.lst[k - 1]
        o_valid = self.v[self.rd_lat]
        o_data, o_last = self.o_data, False
        if o_valid:
            o_last = self.lst[self.rd_lat]
            if not rst:            # CE del registro de salida = v && !i_rst (o_data quieto)
                o_data = int(self.d[self.rd_lat][self.h[self.rd_lat]])
        # ---- escritor
        n_wa, n_wh, n_wd = self.wa, self.wh, self.wd
        if iv:
            a = int(self.tb.w(self.w_ph, self.w_cnt))
            n_wa, n_wh, n_wd = a >> 1, a & 1, idata
        n_we = iv
        wrap = iv and self.w_cnt == T - 1
        trig = iv and self.w_cnt == self.trig
        n_w_cnt = (self.w_cnt + 1) % T if iv else self.w_cnt
        n_w_ph = (self.w_ph + 1) % self.tb.period if wrap else self.w_ph
        # ---- lector
        r_lastpos = self.r_act and self.r_cnt == T - 1
        busy = self.r_act and not r_lastpos
        n_ra, n_rh, n_rlast = self.ra, self.rh, self.rlast
        if self.r_act:
            a = int(self.tb.w(self.r_ph, self.r_cnt))
            n_ra, n_rh, n_rlast = a >> 1, a & 1, r_lastpos
        n_rv = self.r_act
        raw_err = self.r_act and self.same and int(self.tb.q(self.r_cnt)) >= self.w_cnt
        if trig:
            n_r_act, n_r_cnt, n_r_ph = True, 0, (self.w_ph + 1) % self.tb.period
        elif self.r_act:
            n_r_act, n_r_cnt, n_r_ph = not r_lastpos, (self.r_cnt + 1) % T, self.r_ph
        else:
            n_r_act, n_r_cnt, n_r_ph = False, self.r_cnt, self.r_ph
        n_same = (trig or self.same) and not wrap
        n_err = raw_err or (trig and busy)
        # ---- commit
        self.d, self.h, self.v, self.lst = n_d, n_h, n_v, n_l
        self.o_valid, self.o_data, self.o_last = o_valid, o_data, o_last
        self.wa, self.wh, self.wd, self.we = n_wa, n_wh, n_wd, n_we
        self.ra, self.rh, self.rlast, self.rv = n_ra, n_rh, n_rlast, n_rv
        self.w_cnt, self.w_ph = n_w_cnt, n_w_ph
        self.r_act, self.r_cnt, self.r_ph = n_r_act, n_r_cnt, n_r_ph
        self.same = n_same
        self.o_err = n_err
        if rst:
            self.rst()
        # o_valid/o_data/o_last de arriba son la salida registrada: se ven DESPUES de este
        # flanco. Ojo: el registro de salida del RTL es el que carga con v[RD_LAT]; aca se
        # modela como "la salida despues del flanco c es la etapa RD_LAT antes del flanco c".


def run_case(n1, n2, mode, k0, rd_lat, n_coils, rng, gaps=True, gap_last=None, rst_at=None, quiet=False):
    """Devuelve (ok, detalles). gap_last = (bobina, slot, largo): hueco adentro de la ultima
    fila de esa bobina antes del slot dado."""
    ct = CornerTurn(n1, n2, mode, k0, rd_lat)
    T = n1 * n2
    # agenda de entrada: filas contiguas, huecos al azar entre filas
    sched = []                                   # (valid, data) por ciclo
    data_of = {}                                 # (bobina, t) -> dato
    trig_cycle = []
    first_cycle_of_coil = []
    coil = 0
    for j in range(n_coils):
        for r in range(n2):
            g = int(rng.integers(0, 6)) if gaps and rng.random() < 0.3 else 0
            sched += [(False, 0)] * g
            for c in range(n1):
                if gap_last and gap_last[0] == j and r == n2 - 1 and c == gap_last[1]:
                    sched += [(False, 0)] * gap_last[2]
                d = int(rng.integers(0, 1 << 30))
                data_of[(j, r * n1 + c)] = d
                if r == n2 - 1 and c == k0:
                    trig_cycle.append(len(sched))
                if r == 0 and c == 0:
                    first_cycle_of_coil.append(len(sched))
                sched.append((True, d))
    sched += [(False, 0)] * (T + rd_lat + 8)
    outs = []
    errs = []
    for cyc, (v, d) in enumerate(sched):
        ct.step(v, d, rst=(rst_at is not None and cyc == rst_at))
        if ct.o_valid:
            outs.append((cyc, ct.o_data, ct.o_last))
        if ct.o_err:
            errs.append(cyc)
    return ct, outs, errs, data_of, trig_cycle, sched


def part3() -> None:
    print("\n3) Pipeline del RTL ciclo a ciclo (Python puro, chico)")
    rng = np.random.default_rng(11)
    n_run = n_bad = n_skip = 0
    for (n1, n2) in ((16, 8), (32, 8), (8, 16), (64, 32), (32, 16)):
        for mode in (0, 1, 2):
            for k0 in (0, n1 // 2, n1 - 1):
                for rd_lat in (1, 3):
                    tb = Tables(n1, n2, mode)
                    raw0, _, _, _ = margins(n1, n2, mode, k0)
                    if raw0.min() < 1:
                        n_skip += 1
                        continue          # configuracion invalida (la guarda del RTL la corta)
                    n_run += 1
                    n_coils = tb.period + 2 if tb.period <= 10 else 4
                    ct, outs, errs, data_of, trig, sched = run_case(n1, n2, mode, k0, rd_lat, n_coils, rng)
                    T = n1 * n2
                    q = tb.q(np.arange(T))
                    ok_n = len(outs) == n_coils * T
                    ok_d = ok_n and all(outs[j * T + s][1] == data_of[(j, int(q[s]))]
                                        for j in range(n_coils) for s in range(T))
                    ok_lat = ok_n and all(outs[j * T][0] == trig[j] + rd_lat + 2 for j in range(n_coils))
                    ok_last = ok_n and all(outs[i][2] == ((i % T) == T - 1) for i in range(len(outs)))
                    ok_e = not errs
                    if not (ok_n and ok_d and ok_lat and ok_last and ok_e):
                        n_bad += 1
                        check(f"{n1}x{n2} modo {mode} K0 {k0} RD_LAT {rd_lat}", False,
                              f"n {ok_n} datos {ok_d} lat {ok_lat} last {ok_last} sin err {ok_e}")
    check(f"{n_run} casos chicos (5 tamanos x 3 modos x 3 K0 x 2 RD_LAT, {n_skip} invalidos salteados): "
          f"datos == Q, LAT = RD_LAT + 2, o_last, sin o_err", n_bad == 0 and n_run > 0, f"({n_bad} mal)")

    # sin huecos: el lector no tiene burbujas entre bobinas
    for mode in (0, 1, 2):
        n1, n2 = 16, 8
        tb = Tables(n1, n2, mode)
        ct, outs, errs, data_of, trig, sched = run_case(n1, n2, mode, 0, 2, tb.period + 3, rng, gaps=False)
        cyc = np.array([o[0] for o in outs])
        check(f"16x8 modo {mode}, entrada continua: salida continua entre bobinas (sin burbujas)",
              bool(np.all(np.diff(cyc) == 1)) and not errs)

    # reset en el medio: la muestra del ciclo del reset se pierde y la siguiente es t = 0 de una
    # bobina nueva con la fase 0 (la memoria no se borra: no hace falta)
    for mode in (0, 2):
        n1, n2 = 16, 8
        T = n1 * n2
        tb = Tables(n1, n2, mode)
        for rst_at in (40, 3 * T // 2):
            ct, outs, errs, data_of, trig, sched = run_case(n1, n2, mode, 0, 2, 4, rng, gaps=True, rst_at=rst_at)
            post = [d for (v, d) in sched[rst_at + 1:] if v]
            n_full = len(post) // T
            q = tb.q(np.arange(T))
            pre_outs = [o for o in outs if o[0] <= rst_at]
            post_outs = [o for o in outs if o[0] > rst_at + 2]
            exp = [post[j * T + int(q[s])] for j in range(n_full) for s in range(T)]
            got = [o[1] for o in post_outs]
            check(f"16x8 modo {mode}, i_rst en el ciclo {rst_at}: despues del reset {n_full} bobinas == Q "
                  f"(salidas antes: {len(pre_outs)})", got == exp and not errs)

    # hueco ADENTRO de la ultima fila: o_err exactamente donde se lee un dato viejo
    print("   hueco adentro de la ultima fila (viola el contrato de entrada):")
    for (n1, n2, mode, k0, slot, glen) in ((16, 8, 0, 0, 3, 30), (32, 8, 0, 0, 1, 200), (16, 8, 1, 0, 2, 40),
                                           (64, 32, 0, 5, 10, 25), (16, 8, 0, 0, 3, 5)):
        tb = Tables(n1, n2, mode)
        T = n1 * n2
        ct, outs, errs, data_of, trig, sched = run_case(n1, n2, mode, k0, 2, 3, rng, gaps=False,
                                                        gap_last=(1, slot, glen))
        q = tb.q(np.arange(T))
        wrong_cycles = []
        for j in range(3):
            for s in range(T):
                cyc, val, _ = outs[j * T + s]
                if val != data_of[(j, int(q[s]))]:
                    # la posicion s se presenta en el ciclo p y sale despues del flanco
                    # p + RD_LAT + 1; o_err sale despues del flanco p -> cyc - (RD_LAT + 1)
                    wrong_cycles.append(cyc - 3)
        exact = sorted(wrong_cycles) == errs
        print(f"     {n1}x{n2} modo {mode} K0 {k0}, hueco de {glen} antes del slot {slot}: "
              f"{len(wrong_cycles)} lecturas viejas, {len(errs)} ciclos con o_err")
        check(f"o_err == lecturas viejas ({n1}x{n2}, hueco {glen})", exact)


def part4(mod) -> None:
    """Cruce contra los vectores que escribio el tb de C++ (run_regression_sim)."""
    import json
    from pathlib import Path
    mod = Path(mod)
    print(f"\n4) Modelo C++ (vectores de {mod / 'build'}) contra este pipeline, ciclo a ciclo")
    js = json.loads((mod / "testbench" / "corner_turn_tb_regression.json").read_text())
    n_ok = 0
    for c in js["cases"]:
        n1, n2 = c.get("N1", 1024), c.get("N2", 512)
        if n1 * n2 > 4096:
            continue                                   # Python puro: solo los chicos
        vec = mod / "build" / c["name"] / "simulation" / "vectors"
        if not (vec / "expected").exists():
            check(f"{c['name']}: faltan los vectores (correr run_regression_sim)", False)
            continue
        rd = lambda p: [int(x) for x in p.read_text().split()]             # noqa: E731
        ins = {k: rd(vec / "stimuli" / "in_ports" / f"{k}.dat") for k in ("i_rst", "i_valid", "i_data")}
        exp = {k: rd(vec / "expected" / "out_ports" / f"{k}.dat") for k in ("o_valid", "o_last", "o_err", "o_data")}
        ct = CornerTurn(n1, n2, c.get("ADDR_MODE", 0), c.get("K0", 0), c.get("RD_LAT", 8))
        diff = 0
        for k in range(len(ins["i_valid"])):
            ct.step(bool(ins["i_valid"][k]), ins["i_data"][k], rst=bool(ins["i_rst"][k]))
            got = (int(ct.o_valid), int(ct.o_last), int(ct.o_err), ct.o_data)
            if got != (exp["o_valid"][k], exp["o_last"][k], exp["o_err"][k], exp["o_data"][k]):
                diff += 1
        n_ok += diff == 0
        check(f"{c['name']}: {len(ins['i_valid'])} ciclos, C++ == Python", diff == 0, f"({diff} distintos)")
    check("al menos un caso cruzado", n_ok > 0)


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--vectors", default=None, help="carpeta del modulo corner_turn (con build/ de sim)")
    a = ap.parse_args()
    part1()
    part2()
    part3()
    if a.vectors:
        part4(a.vectors)
    print("\n== OK" if not FAILS else f"\n== FALLA: {FAILS}")
    return 0 if not FAILS else 1


if __name__ == "__main__":
    sys.exit(main())
