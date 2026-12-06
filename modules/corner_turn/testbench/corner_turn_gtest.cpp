// corner_turn_gtest.cpp -- corner_turn (modelo ciclo a ciclo) contra la
// definicion del corner-turn in situ, con el estimulo de corner_turn_stimulus.hpp
// (el mismo que usa el tb de sim).
//
// Que se chequea por caso:
//   - Q por definicion (aritmetica de indices, no la tabla de bits) == q_of;
//   - las tablas del generador: addr_of(j, .) == Q^j compuesto a mano, para
//     j = 0 .. 2*PERIOD, y PERIOD es el minimo (W_j != identidad si 0 < j < PERIOD);
//   - el margen RAW de la guarda (raw_margin_min) contra el calculo directo;
//   - la simulacion: cada salida en su ciclo (disparo + LATENCY + s), con el
//     dato (j, Q(s)) bit a bit, o_last en s = T - 1 y en ningun otro lado, y
//     ninguna salida de mas;
//   - o_err exactamente en los ciclos en que se lee una muestra todavia no
//     escrita (solo en los casos con BAD_*), y en esos casos el dato sale mal;
//   - o_data quieto entre salidas;
//   - el lector no tiene burbujas adentro de una bobina; sin huecos de entrada
//     (GAP_PCT = 0, sin BAD ni reset), tampoco entre bobinas.
//
// La simulacion corre una vez, adentro del primer test que la pide (no en
// SetUpTestSuite: una excepcion ahi deja los tests en skipped, doc/08_trampas.md).
#include "corner_turn.hpp"
#include "corner_turn_stimulus.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>

namespace {

using namespace corner_turn;
namespace stim = corner_turn_stimulus;

struct SimRun {
    std::string err;                         // excepcion del modelo
    stim::Schedule sch;
    std::vector<stim::Expected::Out> exp;
    std::vector<bool>   o_valid, o_last, o_err;
    std::vector<word_t> o_data;
};

SimRun simulate()
{
    SimRun r;
    r.sch = stim::build();
    r.exp = stim::expected_all(r.sch);

    rtl::ClockDomain clk;
    corner_turn_model dut;
    rtl::Simulator sim(clk);
    sim.add(dut);
    sim.init();

    const std::size_t nc = r.sch.cycles.size();
    r.o_valid.reserve(nc);
    r.o_last.reserve(nc);
    r.o_err.reserve(nc);
    r.o_data.reserve(nc);
    try {
        for (std::size_t c = 0; c < nc; ++c) {
            const stim::Cycle& in = r.sch.cycles[c];
            dut.i_rst   = bit_t(in.rst);
            dut.i_valid = bit_t(in.valid);
            dut.i_data  = in.data;
            sim.cycle();
            r.o_valid.push_back(dut.o_valid.value().to_bool());
            r.o_last.push_back(dut.o_last.value().to_bool());
            r.o_err.push_back(dut.o_err.value().to_bool());
            r.o_data.push_back(dut.o_data.value());
        }
    }
    catch (const std::exception& e) {
        r.err = e.what();
    }
    std::cout << "[corner_turn_gtest] N1 = " << N1 << ", N2 = " << N2 << ", NB = " << NB << ", RD_LAT = "
              << RD_LAT << ", K0 = " << K0 << ", ADDR_MODE = " << ADDR_MODE << ", PERIOD = " << PERIOD
              << "; " << nc << " ciclos, " << r.sch.runs.size() << " corrida(s), " << r.exp.size()
              << " salidas esperadas\n";
    return r;
}

const SimRun& run()
{
    static const SimRun r = simulate();
    return r;
}

// Q por definicion, con aritmetica de indices.
word_t q_def(word_t s)
{
    const word_t a = s / word_t(N2), k = s % word_t(N2);
    if (ADDR_MODE == 0) {
        return k * word_t(N1) + a;
    }
    const word_t x = (ADDR_MODE == 2) ? (a ^ word_t(N1 / 2)) : a;
    word_t b = 0;
    for (int i = 0; i < LOG2_N1; ++i) b |= ((x >> i) & 1u) << (LOG2_N1 - 1 - i);
    return k * word_t(N1) + b;
}

TEST(CornerTurn, QMatchesDefinition)
{
    long bad = 0;
    for (word_t s = 0; s < word_t(T); ++s) {
        if (q_of(s) != q_def(s)) ++bad;
    }
    EXPECT_EQ(bad, 0) << "q_of distinto de la definicion";
}

TEST(CornerTurn, TablesAreQPowers)
{
    // W_0 = identidad; W_{j+1}(s) = W_j(Q(s))
    std::vector<word_t> w(static_cast<std::size_t>(T));
    std::iota(w.begin(), w.end(), word_t(0));
    std::vector<word_t> q(static_cast<std::size_t>(T));
    for (word_t s = 0; s < word_t(T); ++s) q[s] = q_def(s);
    for (int j = 0; j <= 2 * PERIOD; ++j) {
        long bad = 0, ident = 0;
        for (word_t s = 0; s < word_t(T); ++s) {
            if (addr_of(j % PERIOD, s) != w[s]) ++bad;
            if (w[s] == s) ++ident;
        }
        EXPECT_EQ(bad, 0) << "fase " << j;
        if (j % PERIOD != 0) {
            EXPECT_LT(ident, T) << "W_" << j << " es la identidad: PERIOD no es el minimo";
        }
        std::vector<word_t> nw(w.size());
        for (word_t s = 0; s < word_t(T); ++s) nw[s] = w[q[s]];
        w.swap(nw);
    }
    if (N1 == 1024 && N2 == 512) {
        const int exp = ADDR_MODE == 0 ? 19 : (ADDR_MODE == 1 ? 4 : 8);
        EXPECT_EQ(PERIOD, exp);
    }
}

TEST(CornerTurn, RawMarginGuard)
{
    // directo: posicion s que lee la ultima fila; la escritura del slot c entra en el
    // ciclo c (fila contigua desde 0), el lector presenta s en K0 + 1 + s.
    long m = 1L << 40;
    for (word_t s = 0; s < word_t(T); ++s) {
        const word_t t = q_def(s);
        if (long(t / word_t(N1)) != N2 - 1) continue;
        const long slot = long(t % word_t(N1));
        m = std::min(m, (K0 + 1 + long(s)) - slot);
    }
    EXPECT_EQ(m, raw_margin_min());
    EXPECT_GE(m, 1);
}

TEST(CornerTurn, NoModelException)
{
    EXPECT_TRUE(run().err.empty()) << run().err;
}

TEST(CornerTurn, OutputsArePermutedInputs)
{
    const SimRun& r = run();
    ASSERT_TRUE(r.err.empty()) << r.err;
    std::vector<long> got;
    for (std::size_t c = 0; c < r.o_valid.size(); ++c) {
        if (r.o_valid[c]) got.push_back(long(c));
    }
    ASSERT_EQ(got.size(), r.exp.size()) << "cantidad de salidas";
    long bad_cycle = 0, bad_data = 0, bad_last = 0, first = -1;
    for (std::size_t k = 0; k < got.size(); ++k) {
        const auto& e = r.exp[k];
        const std::size_t c = std::size_t(got[k]);
        if (got[k] != e.cycle) { ++bad_cycle; if (first < 0) first = long(k); }
        if (!e.stale && r.o_data[c] != e.data) { ++bad_data; if (first < 0) first = long(k); }
        if (r.o_last[c] != e.last) { ++bad_last; if (first < 0) first = long(k); }
    }
    EXPECT_EQ(bad_cycle, 0) << "salidas fuera de su ciclo (primera mala: " << first << ")";
    EXPECT_EQ(bad_data, 0) << "datos distintos de la entrada en Q(s) (primera mala: " << first << ")";
    EXPECT_EQ(bad_last, 0) << "o_last mal (primera mala: " << first << ")";
    long stray_last = 0;
    for (std::size_t c = 0; c < r.o_last.size(); ++c) {
        if (r.o_last[c] && !r.o_valid[c]) ++stray_last;
    }
    EXPECT_EQ(stray_last, 0) << "o_last sin o_valid";
}

TEST(CornerTurn, LatencyMatchesFormula)
{
    const SimRun& r = run();
    ASSERT_TRUE(r.err.empty()) << r.err;
    // primera salida de cada bobina: disparo + LATENCY (lo arma expected(); aca se
    // chequea la formula contra los ciclos de disparo de cada corrida)
    std::size_t k = 0;
    long checked = 0;
    for (std::size_t ru = 0; ru < r.sch.runs.size(); ++ru) {
        const stim::Run& run_ = r.sch.runs[ru];
        for (long j = 0; (j * T + TRIG) < long(run_.data.size()); ++j) {
            const long trig = run_.cycle[j * T + TRIG];
            while (k < r.exp.size() && r.exp[k].cycle < trig + LATENCY) ++k;
            if (k >= r.exp.size()) break;
            if (r.exp[k].cycle == trig + LATENCY) {
                ASSERT_LT(std::size_t(r.exp[k].cycle), r.o_valid.size());
                EXPECT_TRUE(r.o_valid[r.exp[k].cycle]) << "bobina " << j << ": sin o_valid en disparo + LATENCY";
                ++checked;
            }
        }
    }
    EXPECT_GT(checked, 0);
}

TEST(CornerTurn, ErrExactlyOnStaleReads)
{
    const SimRun& r = run();
    ASSERT_TRUE(r.err.empty()) << r.err;
    std::vector<bool> exp_err(r.o_err.size(), false);
    long n_stale = 0, stale_ok = 0;
    for (const auto& e : r.exp) {
        if (e.stale) {
            ++n_stale;
            if (std::size_t(e.err_cycle) < exp_err.size()) exp_err[e.err_cycle] = true;
            if (r.o_data[e.cycle] == e.data) ++stale_ok;
        }
    }
    long bad = 0, n_err = 0;
    for (std::size_t c = 0; c < r.o_err.size(); ++c) {
        if (r.o_err[c]) ++n_err;
        if (r.o_err[c] != exp_err[c]) ++bad;
    }
    EXPECT_EQ(bad, 0) << n_err << " ciclos con o_err, " << n_stale << " lecturas viejas esperadas";
    EXPECT_EQ(stale_ok, 0) << "lecturas viejas que igual dieron el dato correcto (casualidad?)";
    if (stim::BAD_COIL < 0) {
        EXPECT_EQ(n_err, 0) << "o_err sin violar el contrato";
    }
    else {
        std::cout << "[corner_turn_gtest] BAD: " << n_stale << " lecturas viejas, " << n_err << " ciclos con o_err\n";
    }
}

TEST(CornerTurn, DataHoldsBetweenValids)
{
    const SimRun& r = run();
    ASSERT_TRUE(r.err.empty()) << r.err;
    long bad = 0, first = -1;
    for (std::size_t c = 1; c < r.o_data.size(); ++c) {
        if (!r.o_valid[c] && r.o_data[c] != r.o_data[c - 1]) {
            ++bad;
            if (first < 0) first = long(c);
        }
    }
    EXPECT_EQ(bad, 0) << "o_data cambia sin o_valid (primer ciclo: " << first << ")";
}

TEST(CornerTurn, NoBubbles)
{
    // Dentro de una bobina el lector nunca para (la pasada 2 necesita cada columna
    // contigua). Con la entrada continua (GAP_PCT = 0, sin BAD ni reset), ademas no
    // hay burbujas entre bobinas: de la primera salida a la ultima, una por ciclo.
    const SimRun& r = run();
    ASSERT_TRUE(r.err.empty()) << r.err;
    // cada salida observada es la esperada k (OutputsArePermutedInputs lo chequea)
    std::vector<long> got;
    for (std::size_t c = 0; c < r.o_valid.size(); ++c) {
        if (r.o_valid[c]) got.push_back(long(c));
    }
    ASSERT_EQ(got.size(), r.exp.size());
    long inside = 0, between = 0;
    for (std::size_t k = 1; k < got.size(); ++k) {
        if (got[k] == got[k - 1] + 1) continue;
        const auto& e0 = r.exp[k - 1];
        const auto& e1 = r.exp[k];
        if (e0.run == e1.run && e0.coil == e1.coil) ++inside; else ++between;
    }
    EXPECT_EQ(inside, 0) << "burbujas adentro de una bobina";
    const bool continuous = stim::GAP_PCT == 0 && stim::BAD_COIL < 0 && stim::RST_AT < 0;
    if (continuous) {
        EXPECT_EQ(long(got.size()), stim::N_COILS * T);
        EXPECT_EQ(between, 0) << "burbujas entre bobinas con la entrada continua";
    }
}

} // namespace
