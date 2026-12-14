#pragma once

#include "rtlsim.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

// -----------------------------------------------------------------------------
// corner_turn.hpp -- modelo ciclo a ciclo del corner-turn IN SITU de la FFT 2D
// (modulo de prueba de la URAM; diseno en doc/diseno_fft2d.md, borrador, F2 a F4
// y F6; teoria verificada en model/corner_turn_theory.py). Es la especificacion
// del RTL (rtl/corner_turn.v): el vm los compara ciclo a ciclo.
//
// Que hace. Entra la salida de la pasada 1 de la FFT 2D de cada bobina: N2 filas
// de N1 muestras, una por ciclo, cada fila contigua (huecos solo ENTRE filas,
// como sale del nucleo fft1d_r22sdf). Indice de escritura t = fila * N1 + slot.
// Sale, una por ciclo y sin huecos dentro de la bobina, la entrada de la pasada
// 2: en la posicion s, la muestra t = Q(s) de la misma bobina, con
//
//   ADDR_MODE 0 (A):          s = c * N2 + k  ->  t = k * N1 + c          (columna c = slot)
//   ADDR_MODE 1 (B):          s = x * N2 + k  ->  t = k * N1 + br(x)      (x natural)
//   ADDR_MODE 2 (B + shift):  s = x * N2 + k  ->  t = k * N1 + br(x ^ N1/2)
//
// IN SITU: una sola memoria de T = N1 * N2 muestras. La bobina j se escribe en
// las direcciones W_j(t) y se lee en W_{j+1}(s) = W_j(Q(s)), asi que la bobina
// j + 1 se escribe exactamente donde se va leyendo la j. Con W_0 = identidad,
// W_j = Q^j: bit i de W_j(s) = s[SRC_j[i]] ^ X_j[i], una permutacion de bits
// (mas un XOR en el modo 2) que se repite cada PERIOD bobinas (19 / 4 / 8 en
// 1024 x 512). El generador es un contador de fase por puerto y un mux de
// PERIOD entradas por bit de direccion.
//
// DOS MUESTRAS POR PALABRA. Palabra de 4*NB bits (64 con NB = 16): direccion
// fisica de NB_ADDR = log2(T) bits, palabra = fis >> 1, mitad = fis & 1. Se
// escribe media palabra (byte write enable: 8 columnas de NB/2 bits; la mitad
// baja son las 4 de abajo) y se lee la palabra entera; un mux elige la mitad.
//
// LECTOR. Arranca la bobina j cuando el escritor de la j recibe la muestra K0 de
// la ULTIMA fila (t = (N2 - 1) * N1 + K0): desde ahi la fila que falta llega
// contigua y el lector no la alcanza nunca. Lee T posiciones seguidas. Margenes
// con la ultima fila contigua (corner_turn_theory.py): RAW >= N2 + K0 en el modo
// A (512 con K0 = 0) y WAR = N1 - 1 - K0 (1023): con K0 = N1 - 1 el lector y el
// escritor de la
// bobina siguiente usan la misma direccion en el mismo flanco y vale la
// lectura read-first (UG573 v1.14 cap. 2: el puerto A se ejecuta antes que el B).
//
// PIPELINE (igual en el RTL). Un registro de direccion en cada puerto (asi la
// escritura y la lectura llegan a la memoria con el mismo retardo); la memoria
// lee antes de escribir (read-first); RD_LAT etapas de lectura (la primera es la
// lectura de la memoria; las demas son las que Vivado puede meter en la URAM:
// OREG y REG_CAS). Como en xpm_memory.sv (2024.2), cada etapa de datos carga con
// el enable de lectura atrasado (en[], sin reset), y aparte va el valid (v[],
// con reset); despues, el mux de mitad y el registro de salida (o_data con CE:
// queda quieto entre salidas). Latencia,
// con la convencion de la FFT (entrada antes del flanco c, salida despues del
// flanco c + LATENCY): de la muestra de disparo al primer o_valid de la bobina,
// LATENCY = RD_LAT + 2.
//
// o_err (pulso registrado, un ciclo despues de detectarlo; el pegajoso va en
// sense_ctrl): (a) RAW: el lector esta en la bobina que todavia se escribe y la
// muestra que lee, Q(s), no se escribio antes de este ciclo (Q(s) >= w_cnt):
// pasa solo si la ultima fila llega con huecos (contrato violado); (b) disparo
// con el lector ocupado (no puede pasar si el escritor va a <= 1 muestra por
// ciclo; queda como chequeo).
//
// i_rst sincronico (activo alto): contadores, fases, valids y o_err. Los datos
// (direcciones, palabras, o_data) y la memoria no se resetean (la URAM no tiene
// reset de contenido; tampoco hace falta: el lector solo lee lo que escribio la
// bobina actual). La muestra del ciclo del reset se descarta.
//
// Tipos: enteros sin signo de 64 bits; i_data y o_data son {im, re} empaquetados
// (2*NB bits), como en la FFT. La palabra de memoria (4*NB bits, hasta 72) se
// guarda como dos mitades de 64 bits (pair_t). El modelo no mira los valores,
// solo los mueve.
//
// Carga generica (corner_turn_model_t<D>): el tipo de la muestra es un
// parametro de plantilla. corner_turn_model = corner_turn_model_t<word_t> es el
// del RTL (y el de este modulo: gtest, sim y vm); la fft2d lo instancia con una
// muestra {re, im} de la FFT para poder correr tambien en modo double. Con
// D != word_t no hay chequeo de rango (el ancho lo fija el tipo de la FFT).
//
// El registro de salida carga con el valid de la ultima etapa Y sin reset
// (CE = v && !i_rst): asi o_data no se mueve en ningun ciclo sin o_valid, ni
// siquiera en el flanco del reset (las etapas de adentro si cargan; sus valid
// se borran y nunca salen).
// -----------------------------------------------------------------------------

#ifndef CORNER_TURN_N1
#define CORNER_TURN_N1 1024           // muestras por fila (pasada 1)
#endif
#ifndef CORNER_TURN_N2
#define CORNER_TURN_N2 512            // filas por bobina (pasada 2)
#endif
#ifndef CORNER_TURN_NB
#define CORNER_TURN_NB 16             // bits por componente (muestra de 2*NB bits)
#endif
#ifndef CORNER_TURN_RD_LAT
#define CORNER_TURN_RD_LAT 8          // etapas de lectura de la memoria (>= 1)
#endif
#ifndef CORNER_TURN_K0
#define CORNER_TURN_K0 0              // muestra de la ultima fila que dispara al lector
#endif
#ifndef CORNER_TURN_ADDR_MODE
#define CORNER_TURN_ADDR_MODE 0       // 0: A (rotacion); 1: B; 2: B + fftshift en x
#endif

namespace corner_turn {

constexpr bool is_pow2(long v) { return v >= 2 && (v & (v - 1)) == 0; }
constexpr int  ilog2(long v) { int r = 0; while ((1L << r) < v) ++r; return r; }

enum parameters : long {
    N1        = CORNER_TURN_N1,
    N2        = CORNER_TURN_N2,
    NB        = CORNER_TURN_NB,
    RD_LAT    = CORNER_TURN_RD_LAT,
    K0        = CORNER_TURN_K0,
    ADDR_MODE = CORNER_TURN_ADDR_MODE
};

enum localparameters : long {
    LOG2_N1    = ilog2(N1),
    LOG2_N2    = ilog2(N2),
    NB_ADDR    = LOG2_N1 + LOG2_N2,           // direccion fisica (palabra + mitad)
    T          = long(N1) * long(N2),         // muestras por bobina
    DEPTH      = T / 2,                       // palabras
    NB_SAMPLE  = 2 * NB,
    NB_WORD    = 4 * NB,
    TRIG       = (long(N2) - 1) * long(N1) + K0,
    LATENCY    = RD_LAT + 2,                  // disparo -> primer o_valid (convencion de la FFT)
    MAX_PERIOD = 64
};

static_assert(is_pow2(N1) && is_pow2(N2), "corner_turn: N1 y N2 tienen que ser potencias de 2 >= 2");
static_assert(NB_ADDR <= 30, "corner_turn: N1 * N2 > 2^30");
static_assert(NB >= 2 && NB <= 18 && NB % 2 == 0,
              "corner_turn: NB tiene que ser par y estar en [2, 18] (palabra de 4*NB <= 72 bits)");
static_assert(RD_LAT >= 1 && RD_LAT <= 16, "corner_turn: RD_LAT tiene que estar en [1, 16]");
static_assert(K0 >= 0 && K0 < N1, "corner_turn: K0 tiene que estar en [0, N1 - 1]");
static_assert(ADDR_MODE >= 0 && ADDR_MODE <= 2, "corner_turn: ADDR_MODE tiene que ser 0, 1 o 2");

using bit_t  = rtl::bit_t;
using word_t = std::uint64_t;
using pair_t = std::array<word_t, 2>;     // palabra de memoria: {mitad 0, mitad 1}

// ------------------------------------------------------------ Q y las tablas
// Q como permutacion de bits + XOR: bit i de Q(s) = s[q_src(i)] ^ q_xor(i).
constexpr int q_src(int i)
{
    if (ADDR_MODE == 0) {           // t[n1b-1:0] = c = s[nb-1:n2b]; t[nb-1:n1b] = k = s[n2b-1:0]
        return i < LOG2_N1 ? i + int(LOG2_N2) : i - int(LOG2_N1);
    }
    // B: t[n1b-1:0] = br(x ^ f), x = s[nb-1:n2b]: bit i de br(x) = x[n1b-1-i] = s[n2b+n1b-1-i]
    return i < LOG2_N1 ? int(LOG2_N2 + LOG2_N1) - 1 - i : i - int(LOG2_N1);
}

constexpr int q_xor(int i)
{
    // modo 2: f = N1/2 (el bit n1b-1 de x), que despues del bit-reverse es el bit 0 de t
    return (ADDR_MODE == 2 && i == 0) ? 1 : 0;
}

constexpr word_t q_of(word_t s)
{
    word_t t = 0;
    for (int i = 0; i < NB_ADDR; ++i) {
        t |= (((s >> q_src(i)) & 1u) ^ word_t(q_xor(i))) << i;
    }
    return t;
}

struct Tables {
    int period = 0;
    std::array<std::array<int, NB_ADDR>, MAX_PERIOD> src {};
    std::array<std::array<int, NB_ADDR>, MAX_PERIOD> xr {};
};

// W_0 = identidad; W_{j+1} = W_j o Q: src[j+1][i] = q_src(src[j][i]),
// x[j+1][i] = x[j][i] ^ q_xor(src[j][i]).
constexpr Tables make_tables()
{
    Tables tb {};
    for (int i = 0; i < NB_ADDR; ++i) {
        tb.src[0][i] = i;
        tb.xr[0][i]  = 0;
    }
    for (int j = 0; j + 1 < MAX_PERIOD; ++j) {
        bool id = true;
        for (int i = 0; i < NB_ADDR; ++i) {
            const int s = tb.src[j][i];
            tb.src[j + 1][i] = q_src(s);
            tb.xr[j + 1][i]  = tb.xr[j][i] ^ q_xor(s);
            id = id && tb.src[j + 1][i] == i && tb.xr[j + 1][i] == 0;
        }
        if (id) {
            tb.period = j + 1;
            return tb;
        }
    }
    tb.period = 0;      // no volvio a la identidad en MAX_PERIOD bobinas
    return tb;
}

constexpr Tables TABLES = make_tables();
constexpr int    PERIOD = TABLES.period;

static_assert(PERIOD >= 1 && PERIOD < MAX_PERIOD, "corner_turn: el generador no tiene periodo < 64");

constexpr word_t addr_of(int phase, word_t s)
{
    word_t a = 0;
    for (int i = 0; i < NB_ADDR; ++i) {
        a |= (((s >> TABLES.src[phase][i]) & 1u) ^ word_t(TABLES.xr[phase][i])) << i;
    }
    return a;
}

// Margen RAW minimo (en flancos) con la ultima fila contigua: s + 1 + K0 - slot(Q(s))
// para las posiciones s que leen la ultima fila (corner_turn_theory.py, parte 2).
// Tiene que ser >= 1.
constexpr long raw_margin_min()
{
    long m = 1L << 40;
    for (long x = 0; x < N1; ++x) {
        const long   s    = x * long(N2) + (long(N2) - 1);       // ultima fila de la columna x
        const word_t t    = q_of(word_t(s));
        const long   slot = long(t % word_t(N1));
        const long   v    = s + 1 + K0 - slot;
        if (v < m) {
            m = v;
        }
    }
    return m;
}

static_assert(raw_margin_min() >= 1,
              "corner_turn: con este ADDR_MODE, N1 y N2 el lector alcanza al escritor en la ultima fila: "
              "subir K0 (la opcion B necesita K0 > 0 si N1 >= 4 N2)");

// ------------------------------------------------------------------- modelo
template <class D = word_t>
class corner_turn_model_t final : public rtl::Module {
public:
    using data_t = D;
    using word2_t = std::array<D, 2>;     // palabra de memoria: {mitad 0, mitad 1}

    corner_turn_model_t() : mem_(static_cast<std::size_t>(DEPTH), word2_t{}) {}

    // --------------------------------------------------------------- puertos
    rtl::InPort<bit_t>   i_rst;           // sincronico, activo alto
    rtl::InPort<bit_t>   i_valid;
    rtl::InPort<D>       i_data;          // 2*NB bits, {im, re}

    rtl::OutPort<bit_t>  o_valid;
    rtl::OutPort<bit_t>  o_last;          // ultima muestra de la bobina
    rtl::OutPort<bit_t>  o_err;
    rtl::OutPort<D>      o_data;          // 2*NB bits

    // Depuracion (no son puertos del RTL).
    int    dbg_w_phase()  const { return w_ph.o; }
    int    dbg_r_phase()  const { return r_ph.o; }
    word_t dbg_w_cnt()    const { return w_cnt.o; }
    word_t dbg_r_cnt()    const { return r_cnt.o; }
    bool   dbg_r_active() const { return r_act.o; }

    void connect_clocks(rtl::ClockDomain& clk) override
    {
        clk.add(w_cnt);  clk.add(w_ph);   clk.add(same);
        clk.add(r_act);  clk.add(r_cnt);  clk.add(r_ph);
        clk.add(wa);     clk.add(wh);     clk.add(wd);     clk.add(we);
        clk.add(ra);     clk.add(rh);     clk.add(rlast);  clk.add(rv);
        for (auto& r : v)   clk.add(r);
        for (auto& r : en)  clk.add(r);
        for (auto& r : d)   clk.add(r);
        for (auto& r : h)   clk.add(r);
        for (auto& r : lst) clk.add(r);
        clk.add(ov);     clk.add(olast);  clk.add(oerr);   clk.add(odata);
    }

    void init() override
    {
        i_rst   = bit_t(false);
        i_valid = bit_t(false);
        i_data  = D{};
        o_valid = bit_t(false);
        o_last  = bit_t(false);
        o_err   = bit_t(false);
        o_data  = D{};

        w_cnt.set_initial_value(0);  w_ph.set_initial_value(0);   same.set_initial_value(false);
        r_act.set_initial_value(false);  r_cnt.set_initial_value(0);  r_ph.set_initial_value(0);
        wa.set_initial_value(0);  wh.set_initial_value(false);  wd.set_initial_value(D{});  we.set_initial_value(false);
        ra.set_initial_value(0);  rh.set_initial_value(false);  rlast.set_initial_value(false);
        rv.set_initial_value(false);
        for (auto& r : v)   r.set_initial_value(false);
        for (auto& r : en)  r.set_initial_value(false);
        for (auto& r : d)   r.set_initial_value(word2_t{});
        for (auto& r : h)   r.set_initial_value(false);
        for (auto& r : lst) r.set_initial_value(false);
        ov.set_initial_value(false);  olast.set_initial_value(false);  oerr.set_initial_value(false);
        odata.set_initial_value(D{});
        // La URAM arranca en 0 (UG573 v1.14 cap. 2); el RTL simulado, en X. No se ve
        // en ningun caso: nunca se lee algo que la bobina actual no escribio.
        std::fill(mem_.begin(), mem_.end(), word2_t{});
        cycle_ = 0;
    }

    void combinational() override
    {
        o_valid = bit_t(ov.o);
        o_last  = bit_t(olast.o);
        o_err   = bit_t(oerr.o);
        o_data  = odata.o;
    }

    void sequential() override
    {
        // Lo que no se asigna mantiene su valor (el Simulator hace i = o antes de
        // llamar aca): eso es el clock enable.
        const bool   rst = i_rst.value().to_bool();
        const bool   iv  = i_valid.value().to_bool();
        const D      din = i_data.value();
        if constexpr (std::is_same_v<D, word_t>) {
            if (iv && (din >> NB_SAMPLE) != 0) {
                throw std::range_error("corner_turn: i_data = " + std::to_string(din) +
                                       " no entra en 2*NB bits (ciclo " + std::to_string(cycle_) + ")");
            }
        }

        // ---------------------------------- memoria: primero la lectura (read-first)
        v[0].i  = rv.o;
        en[0].i = rv.o;
        if (rv.o) {
            d[0].i   = mem_[static_cast<std::size_t>(ra.o)];
            h[0].i   = rh.o;
            lst[0].i = rlast.o;
        }
        if (we.o) {
            mem_[static_cast<std::size_t>(wa.o)][wh.o ? 1 : 0] = wd.o;    // media palabra (BWE)
        }
        // etapas 2 .. RD_LAT (indices 1 .. RD_LAT - 1), CE = enable de la etapa anterior
        for (int k = 1; k < RD_LAT; ++k) {
            v[k].i  = v[k - 1].o;
            en[k].i = en[k - 1].o;
            if (en[k - 1].o) {
                d[k].i   = d[k - 1].o;
                h[k].i   = h[k - 1].o;
                lst[k].i = lst[k - 1].o;
            }
        }
        // registro de salida (mux de mitad), CE = valid de la ultima etapa
        const bool vl = v[RD_LAT - 1].o;
        ov.i    = vl;
        olast.i = vl && lst[RD_LAT - 1].o;
        if (vl && !rst) {
            odata.i = d[RD_LAT - 1].o[h[RD_LAT - 1].o ? 1 : 0];
        }

        // ----------------------------------------------------------- escritor
        if (iv) {
            const word_t a = addr_of(w_ph.o, w_cnt.o);
            wa.i = a >> 1;
            wh.i = (a & 1u) != 0;
            wd.i = din;
        }
        we.i = iv;
        const bool wrap = iv && w_cnt.o == word_t(T - 1);
        const bool trig = iv && w_cnt.o == word_t(TRIG);
        if (iv) {
            w_cnt.i = wrap ? word_t(0) : w_cnt.o + 1;
        }
        if (wrap) {
            w_ph.i = (w_ph.o + 1) % PERIOD;
        }

        // ------------------------------------------------------------- lector
        const bool r_lastpos = r_act.o && r_cnt.o == word_t(T - 1);
        const bool busy      = r_act.o && !r_lastpos;
        if (r_act.o) {
            const word_t a = addr_of(r_ph.o, r_cnt.o);
            ra.i    = a >> 1;
            rh.i    = (a & 1u) != 0;
            rlast.i = r_lastpos;
        }
        rv.i = r_act.o;
        const bool raw_err = r_act.o && same.o && q_of(r_cnt.o) >= w_cnt.o;
        if (trig) {
            r_act.i = true;
            r_cnt.i = 0;
            r_ph.i  = (w_ph.o + 1) % PERIOD;
        }
        else if (r_act.o) {
            r_act.i = !r_lastpos;
            r_cnt.i = r_lastpos ? word_t(0) : r_cnt.o + 1;
        }
        same.i = (trig || same.o) && !wrap;
        oerr.i = raw_err || (trig && busy);

        // ------------------------------------------- reset sincronico (control)
        if (rst) {
            w_cnt.i = 0;  w_ph.i = 0;  same.i = false;
            r_act.i = false;  r_cnt.i = 0;  r_ph.i = 0;
            we.i = false;  rv.i = false;
            for (auto& r : v) r.i = false;
            ov.i = false;  olast.i = false;  oerr.i = false;
        }

        ++cycle_;
    }

private:
    std::vector<word2_t> mem_;
    std::uint64_t       cycle_ {0};

    // escritor
    rtl::Reg<word_t> w_cnt {};      // muestra t de la bobina que se escribe
    rtl::Reg<int>    w_ph {};       // fase de la bobina que se escribe (mod PERIOD)
    rtl::Reg<bool>   same {};       // el lector esta en la bobina que todavia se escribe
    // lector
    rtl::Reg<bool>   r_act {};
    rtl::Reg<word_t> r_cnt {};      // posicion s
    rtl::Reg<int>    r_ph {};
    // registros de direccion (puerto de escritura y de lectura)
    rtl::Reg<word_t> wa {};
    rtl::Reg<bool>   wh {};
    rtl::Reg<D>      wd {};
    rtl::Reg<bool>   we {};
    rtl::Reg<word_t> ra {};
    rtl::Reg<bool>   rh {};
    rtl::Reg<bool>   rlast {};
    rtl::Reg<bool>   rv {};
    // etapas de lectura: [0] es la lectura de la memoria, [RD_LAT - 1] la ultima
    std::array<rtl::Reg<bool>,   RD_LAT> v {};     // valid (con reset)
    std::array<rtl::Reg<bool>,   RD_LAT> en {};    // enable de los datos (sin reset)
    std::array<rtl::Reg<word2_t>, RD_LAT> d {};
    std::array<rtl::Reg<bool>,   RD_LAT> h {};
    std::array<rtl::Reg<bool>,   RD_LAT> lst {};
    // salida
    rtl::Reg<bool>   ov {};
    rtl::Reg<bool>   olast {};
    rtl::Reg<bool>   oerr {};
    rtl::Reg<D>      odata {};
};

using corner_turn_model = corner_turn_model_t<word_t>;      // el del RTL

} // namespace corner_turn
