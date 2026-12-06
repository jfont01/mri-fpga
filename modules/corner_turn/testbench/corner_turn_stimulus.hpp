#pragma once

// -----------------------------------------------------------------------------
// corner_turn_stimulus.hpp -- estimulo y referencia funcional de corner_turn,
// comunes al testbench de sim (corner_turn_tb.cpp) y al gtest: con el mismo caso
// del JSON los dos ven exactamente los mismos ciclos.
//
// No hay vectores de Python: la referencia es la definicion (la salida de la
// bobina j en la posicion s es la entrada de la bobina j en t = Q(s)), calculada
// aca sin mirar el modelo. La teoria del pipeline (latencia, margenes, o_err)
// esta verificada aparte en model/corner_turn_theory.py.
//
// Ciclo a ciclo (build):
//
//   RST_HEAD = 2 ciclos con i_rst = 1 (y basura con i_valid al azar) al principio.
//   N_COILS bobinas de N2 filas de N1 muestras; cada fila contigua.
//   CORNER_TURN_GAP_PCT  antes de cada fila, con probabilidad GAP_PCT %, un hueco
//                        de 1 a GAP_MAX ciclos (i_valid = 0, i_data basura).   (0)
//   CORNER_TURN_GAP_MAX                                                     (8)
//   CORNER_TURN_SEED     semilla (std::mt19937_64 crudo: igual en cualquier PC,
//                        como en unfold_stimulus.hpp).                       (1)
//   CORNER_TURN_N_COILS  bobinas.                                           (3)
//   CORNER_TURN_RST_AT   >= 0: antes de la muestra numero RST_AT (contando todas
//                        las validas) se mete un ciclo con i_rst = 1 (con
//                        i_valid = 1 y basura: el reset la tiene que descartar).
//                        La siguiente muestra es t = 0 de una bobina nueva.  (-1)
//   CORNER_TURN_BAD_COIL >= 0: hueco de BAD_LEN ciclos ADENTRO de la ultima fila
//   CORNER_TURN_BAD_SLOT de esa bobina, antes del slot BAD_SLOT (viola el
//   CORNER_TURN_BAD_LEN  contrato; tiene que saltar o_err donde corresponde). (-1, 0, 0)
//   Cola: T + LATENCY + 4 ciclos sin entrada (el lector de la ultima bobina
//   termina solo).
// -----------------------------------------------------------------------------

#include "corner_turn.hpp"

#include <cstddef>
#include <cstdint>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#ifndef CORNER_TURN_N_COILS
#define CORNER_TURN_N_COILS 3
#endif
#ifndef CORNER_TURN_GAP_PCT
#define CORNER_TURN_GAP_PCT 0
#endif
#ifndef CORNER_TURN_GAP_MAX
#define CORNER_TURN_GAP_MAX 8
#endif
#ifndef CORNER_TURN_SEED
#define CORNER_TURN_SEED 1
#endif
#ifndef CORNER_TURN_RST_AT
#define CORNER_TURN_RST_AT -1
#endif
#ifndef CORNER_TURN_BAD_COIL
#define CORNER_TURN_BAD_COIL -1
#endif
#ifndef CORNER_TURN_BAD_SLOT
#define CORNER_TURN_BAD_SLOT 0
#endif
#ifndef CORNER_TURN_BAD_LEN
#define CORNER_TURN_BAD_LEN 0
#endif

namespace corner_turn_stimulus {

using corner_turn::word_t;

constexpr long          N_COILS  = CORNER_TURN_N_COILS;
constexpr int           GAP_PCT  = CORNER_TURN_GAP_PCT;
constexpr int           GAP_MAX  = CORNER_TURN_GAP_MAX;
constexpr std::uint64_t SEED     = CORNER_TURN_SEED;
constexpr long          RST_AT   = CORNER_TURN_RST_AT;
constexpr long          BAD_COIL = CORNER_TURN_BAD_COIL;
constexpr long          BAD_SLOT = CORNER_TURN_BAD_SLOT;
constexpr long          BAD_LEN  = CORNER_TURN_BAD_LEN;
constexpr int           RST_HEAD = 2;

static_assert(N_COILS >= 1 && N_COILS <= 64, "corner_turn_stimulus: N_COILS tiene que estar en [1, 64]");
static_assert(GAP_PCT >= 0 && GAP_PCT <= 100, "corner_turn_stimulus: GAP_PCT tiene que estar en [0, 100]");
static_assert(GAP_MAX >= 1, "corner_turn_stimulus: GAP_MAX tiene que ser >= 1");
static_assert(BAD_COIL < N_COILS, "corner_turn_stimulus: BAD_COIL >= N_COILS");
static_assert(BAD_SLOT >= 0 && BAD_SLOT < corner_turn::N1, "corner_turn_stimulus: BAD_SLOT fuera de [0, N1)");
static_assert(BAD_LEN >= 0, "corner_turn_stimulus: BAD_LEN < 0");

struct Cycle {
    bool   rst   = false;
    bool   valid = false;
    word_t data  = 0;
};

// Una "corrida" es lo que ve el modulo entre dos resets: sus muestras validas en
// orden (bobina k / T, indice t = k % T) y el ciclo en que entro cada una.
struct Run {
    long                first_cycle = 0;   // primer ciclo despues del reset
    std::vector<word_t> data;
    std::vector<long>   cycle;
};

struct Schedule {
    std::vector<Cycle> cycles;
    std::vector<Run>   runs;
};

inline word_t sample_mask()
{
    return (word_t(1) << corner_turn::NB_SAMPLE) - 1;
}

inline Schedule build()
{
    using namespace corner_turn;
    Schedule sch;
    std::mt19937_64 rng(SEED);
    auto rnd_pct = [&rng]() { return int(rng() % 100u); };
    auto junk = [&rng]() { return rng() & sample_mask(); };

    for (int k = 0; k < RST_HEAD; ++k) {
        sch.cycles.push_back({true, (rng() & 1u) != 0, junk()});
    }
    long n_valid = 0;
    for (long j = 0; j < N_COILS; ++j) {
        for (long r = 0; r < N2; ++r) {
            if (GAP_PCT > 0 && rnd_pct() < GAP_PCT) {
                const long g = 1 + long(rng() % std::uint64_t(GAP_MAX));
                for (long k = 0; k < g; ++k) sch.cycles.push_back({false, false, junk()});
            }
            for (long c = 0; c < N1; ++c) {
                if (j == BAD_COIL && r == N2 - 1 && c == BAD_SLOT) {
                    for (long k = 0; k < BAD_LEN; ++k) sch.cycles.push_back({false, false, junk()});
                }
                if (n_valid == RST_AT) {
                    sch.cycles.push_back({true, true, junk()});
                }
                sch.cycles.push_back({false, true, junk()});
                ++n_valid;
            }
        }
    }
    const long tail = T + LATENCY + 4;
    for (long k = 0; k < tail; ++k) sch.cycles.push_back({false, false, junk()});

    // corridas
    for (long c = 0; c < long(sch.cycles.size()); ++c) {
        const Cycle& cy = sch.cycles[c];
        if (cy.rst) {
            if (sch.runs.empty() || !sch.runs.back().data.empty()) {
                sch.runs.push_back(Run{});
            }
            sch.runs.back().first_cycle = c + 1;
            continue;
        }
        if (cy.valid) {
            if (sch.runs.empty()) sch.runs.push_back(Run{});
            sch.runs.back().data.push_back(cy.data);
            sch.runs.back().cycle.push_back(c);
        }
    }
    return sch;
}

// Lo que tiene que salir de una corrida, por definicion: para cada bobina j cuya
// muestra de disparo entro, el lector arranca en trig_j + 1 y lee T posiciones
// seguidas; en la posicion s sale la entrada (j, Q(s)) si se escribio antes, y
// "stale" (dato viejo, o_err) si no.
struct Expected {
    struct Out {
        long   cycle;        // ciclo (despues del sim.cycle() numero cycle) en que sale
        word_t data;         // valor correcto (si stale, igual sale otra cosa)
        bool   last;
        bool   stale;        // la muestra Q(s) no se habia escrito: o_err
        long   err_cycle;    // ciclo en que se ve o_err (si stale)
        long   run;          // corrida (entre resets)
        long   coil;         // bobina dentro de la corrida
        long   s;            // posicion de lectura
    };
    std::vector<Out>  outs;
    std::vector<long> trig;  // ciclo de la muestra de disparo de cada bobina
};

inline Expected expected(const Run& run, long cut_cycle, long run_idx)
{
    using namespace corner_turn;
    Expected e;
    const long n_coils = long(run.data.size()) / T + ((long(run.data.size()) % T) > TRIG ? 1 : 0);
    for (long j = 0; j < n_coils; ++j) {
        const long trig_k = j * T + TRIG;
        if (trig_k >= long(run.data.size())) break;
        const long tc = run.cycle[trig_k];
        e.trig.push_back(tc);
        for (long s = 0; s < T; ++s) {
            const long p = tc + 1 + s;                 // ciclo en que el lector presenta s
            const long out_cycle = p + RD_LAT + 1;     // sale despues del flanco p + RD_LAT + 1
            if (p >= cut_cycle) break;                 // el reset corta al lector
            if (out_cycle >= cut_cycle) break;         // y descarta lo que estaba en vuelo
            const long k = j * T + long(q_of(word_t(s)));
            const bool written = k < long(run.data.size()) && run.cycle[k] < p;
            Expected::Out o;
            o.cycle = out_cycle;
            o.data  = k < long(run.data.size()) ? run.data[k] : 0;
            o.last  = (s == T - 1);
            o.stale = !written;
            o.err_cycle = p;
            o.run  = run_idx;
            o.coil = j;
            o.s    = s;
            e.outs.push_back(o);
        }
    }
    return e;
}

// Todas las salidas esperadas del estimulo, en orden, con los cortes del reset.
inline std::vector<Expected::Out> expected_all(const Schedule& sch)
{
    std::vector<Expected::Out> all;
    for (std::size_t r = 0; r < sch.runs.size(); ++r) {
        // la corrida r termina en el ciclo del reset siguiente (si hay)
        long cut = long(sch.cycles.size()) + (1L << 40);
        if (r + 1 < sch.runs.size()) cut = sch.runs[r + 1].first_cycle - 1;
        const Expected e = expected(sch.runs[r], cut, long(r));
        all.insert(all.end(), e.outs.begin(), e.outs.end());
    }
    return all;
}

} // namespace corner_turn_stimulus
