#pragma once

// -----------------------------------------------------------------------------
// fft2d.hpp -- modelo ciclo a ciclo de la IFFT 2D por bobina (paso 5 del plan de
// la FFT 2D), con el CORNER-TURN IN SITU entre las dos pasadas (corner_turn,
// doc/diseno_fft2d.md F1-F6; plan, seccion 9, paso 3).
//
//   i_* -> nucleo 1 (fft1d_r22sdf, N1 = largo de fila) -> registro de frontera
//       -> corner_turn (una sola memoria de T = N1 * N2 muestras, 64 URAM)
//       -> registro de frontera -> nucleo 2 (N2 = filas) -> o_*
//
// Convenciones (bitacora, seccion 3.8):
//   * Entrada por bobina: N2 filas k' de N1 muestras r cada una, readout
//     contiguo (K_hw[l, k', r]). Cada fila entra sin huecos (el SDF lo exige);
//     entre filas puede haber huecos.
//   * Pasada 1 sobre r, pasada 2 sobre k', las dos con INVERSE = 1 (e^{+j}).
//   * La pasada 1 escribe cada salida en el orden en que sale (slot t, que es
//     bit-reversed): muestra t = fila * N1 + slot de la bobina.
//   * La pasada 2 lee por columnas: slot t1 = 0..N1-1 y, dentro de cada una,
//     k' = 0..N2-1 en orden natural (corner_turn ADDR_MODE 0, generador A,
//     decision F4). El corner-turn es una transposicion pura.
//   * Salida: muestra o = t1 * N2 + t2 de la bobina = A[p = br(t2), x = br(t1)],
//     con A = 2^-(S1+S2) * sum_{k',r} K[k', r] e^{+j2pi(r x / N1 + k' p / N2)}.
//
// Corner-turn (modulo corner_turn, su cabecera tiene el detalle): la bobina j
// se escribe donde se va leyendo la j - 1 (direcciones W_j = Q^j). El lector
// arranca la bobina cuando el escritor recibe la muestra K0 de la ULTIMA fila
// y lee T posiciones seguidas, una por ciclo: la pasada 2 recibe cada bobina
// sin huecos. Con la entrada a <= 1 muestra por ciclo y filas contiguas no
// puede haber lectura vieja ni disparo con el lector ocupado; si pasara, el
// corner_turn levanta o_err (pulso), que sale como o_err de la fft2d.
//
// Registros de frontera: uno entre el nucleo 1 y el corner_turn y otro entre
// el corner_turn y el nucleo 2 (valid + dato), los que va a tener el RTL para
// que las rutas entre la URAM y los DSP no entren en el camino critico. El de
// la frontera 2 pone el dato en 0 cuando no hay valid (como el nucleo 1 a su
// salida): el nucleo 2 ve ceros en los huecos entre bobinas, igual que antes.
//
// i_rst (sincronico, activo alto; rtl/fft2d.v): va a los dos nucleos y al
// corner_turn, y lleva a 0 los valid de las fronteras y el contador de salida
// (los datos de las fronteras no se resetean). La muestra del ciclo del reset
// se descarta. Despues del reset la fft2d arranca como recien configurada: la
// memoria tiene basura de antes, pero el lector solo lee lo que escribio la
// bobina actual y el generador vuelve a la fase 0.
//
// Latencia hasta el primer o_valid, con la misma convencion que el modelo 1D
// (la muestra 0 entra antes del flanco 0; una salida "en el ciclo c" esta
// despues del flanco c). Con esa convencion un registro solo tiene latencia 0 y
// cada conexion entre dos modulos suma 1 (la salida de despues del flanco c la
// toma el siguiente en el flanco c + 1). Aca hay 4 conexiones: nucleo 1 ->
// frontera 1 -> corner_turn -> frontera 2 -> nucleo 2. Entonces
//
//     L2D = L1 + (N2 - 1) * N1 + K0 + (RD_LAT + 2) + 4 + L2
//
// L1 hasta que sale la muestra 0 de la pasada 1; (N2 - 1) * N1 + K0 hasta la
// muestra de disparo; RD_LAT + 2 del corner_turn (corner_turn::LATENCY); L2 de
// la pasada 2. Con 1024 x 512, RD_LAT = 8 y K0 = 0:
// 1040 + 523264 + 0 + 10 + 4 + 527 = 524845. Sin los registros de frontera
// serian 2 conexiones (524843); el ping-pong ideal de antes daba
// L1 + T + 2 + L2 = 525857 (tambien 2 conexiones): el in situ empieza a leer en
// la ultima fila, sin esperar la bobina entera.
//
// Formatos: los del modelo 1D (de compilacion, comunes a los dos nucleos). Se
// pueden fijar con FFT2D_NB, FFT2D_NBF, FFT2D_NB_TW, ... (los pasa el JSON con
// auto_defines) o directamente con FFT1D_R22SDF_*. Por defecto, los elegidos:
// 20/18/16. El corner_turn tambien es de compilacion: N1, N2, NB = NB_OUT,
// RD_LAT (FFT2D_CT_RD_LAT, default 8) y K0 (FFT2D_CT_K0, default 0) salen de
// los FFT2D_*; ADDR_MODE es 0. El resto (mascaras, twiddles, CMUL_PIPE,
// INVERSE) es de elaboracion: fft2d::Params, con defaults en FFT2D_*; N1 y N2
// de Params tienen que coincidir con los compilados (validate()).
// -----------------------------------------------------------------------------

#ifndef FFT2D_NB
#define FFT2D_NB 20
#endif
#ifndef FFT2D_NBF
#define FFT2D_NBF (FFT2D_NB - 1)
#endif
#ifndef FFT2D_NB_TW
#define FFT2D_NB_TW 18
#endif
#ifndef FFT2D_NB_IN
#define FFT2D_NB_IN 16
#endif
#ifndef FFT2D_NB_OUT
#define FFT2D_NB_OUT 16
#endif

#ifndef FFT1D_R22SDF_NB
#define FFT1D_R22SDF_NB FFT2D_NB
#endif
#ifndef FFT1D_R22SDF_NBF
#define FFT1D_R22SDF_NBF FFT2D_NBF
#endif
#ifndef FFT1D_R22SDF_NB_TW
#define FFT1D_R22SDF_NB_TW FFT2D_NB_TW
#endif
#if defined(FFT2D_NBF_TW) && !defined(FFT1D_R22SDF_NBF_TW)
#define FFT1D_R22SDF_NBF_TW FFT2D_NBF_TW
#endif
#ifndef FFT1D_R22SDF_NB_IN
#define FFT1D_R22SDF_NB_IN FFT2D_NB_IN
#endif
#if defined(FFT2D_NBF_IN) && !defined(FFT1D_R22SDF_NBF_IN)
#define FFT1D_R22SDF_NBF_IN FFT2D_NBF_IN
#endif
#ifndef FFT1D_R22SDF_NB_OUT
#define FFT1D_R22SDF_NB_OUT FFT2D_NB_OUT
#endif
#if defined(FFT2D_NBF_OUT) && !defined(FFT1D_R22SDF_NBF_OUT)
#define FFT1D_R22SDF_NBF_OUT FFT2D_NBF_OUT
#endif

#include "../../fft1d_r22sdf/cpp/fft1d_r22sdf.hpp"

#include <stdexcept>
#include <string>
#include <vector>

/*
 * Parametros de elaboracion por defecto: la configuracion de produccion. Las
 * rutas de twiddles son relativas a la carpeta del modulo fft2d (desde donde
 * corren los runners).
 */
#ifndef FFT2D_N1
#define FFT2D_N1 1024                // pasada 1: largo de fila (readout)
#endif
#ifndef FFT2D_N2
#define FFT2D_N2 512                 // pasada 2: filas por bobina (phase-encode)
#endif
#ifndef FFT2D_SCALE_MASK1
#define FFT2D_SCALE_MASK1 801        // provisoria (bitacora, seccion 4.8)
#endif
#ifndef FFT2D_SCALE_MASK2
#define FFT2D_SCALE_MASK2 384
#endif
#ifndef FFT2D_TW_DIR1
#define FFT2D_TW_DIR1 ../fft1d_r22sdf/rtl/twiddles/n1024_tw18
#endif
#ifndef FFT2D_TW_DIR2
#define FFT2D_TW_DIR2 ../fft1d_r22sdf/rtl/twiddles/n512_tw18
#endif
#ifndef FFT2D_CMUL_PIPE
#define FFT2D_CMUL_PIPE 1
#endif
#ifndef FFT2D_INVERSE
#define FFT2D_INVERSE 1
#endif
// Redondeo convergente (empates al par) en las mariposas que escalan y en la
// salida de los dos nucleos (fft1d_r22sdf, ROUND_CONV). Default 1 (desde el
// 2026-11-15); 0 = half-up.
#ifndef FFT2D_ROUND_CONV
#define FFT2D_ROUND_CONV 1
#endif
// corner_turn: etapas de lectura de la URAM y muestra de la ultima fila que
// dispara al lector (doc/diseno_fft2d.md F6; RD_LAT = 8 decidido el 2026-12-06)
#ifndef FFT2D_CT_RD_LAT
#define FFT2D_CT_RD_LAT 8
#endif
#ifndef FFT2D_CT_K0
#define FFT2D_CT_K0 0
#endif

// El corner_turn es de compilacion: se ata a la configuracion de la fft2d.
#ifndef CORNER_TURN_N1
#define CORNER_TURN_N1 FFT2D_N1
#endif
#ifndef CORNER_TURN_N2
#define CORNER_TURN_N2 FFT2D_N2
#endif
#ifndef CORNER_TURN_NB
#define CORNER_TURN_NB FFT1D_R22SDF_NB_OUT
#endif
#ifndef CORNER_TURN_RD_LAT
#define CORNER_TURN_RD_LAT FFT2D_CT_RD_LAT
#endif
#ifndef CORNER_TURN_K0
#define CORNER_TURN_K0 FFT2D_CT_K0
#endif
#ifndef CORNER_TURN_ADDR_MODE
#define CORNER_TURN_ADDR_MODE 0
#endif

#include "../../corner_turn/cpp/corner_turn.hpp"

namespace fft2d {

using fft1d_r22sdf::bit_t;
using fft1d_r22sdf::in_t;
using fft1d_r22sdf::out_t;

// El corner_turn guarda la salida de la pasada 1, que entra a la pasada 2:
// tiene que entrar sin perdida en el formato de entrada.
static_assert(fft1d_r22sdf::NBF_IN >= fft1d_r22sdf::NBF_OUT &&
              (fft1d_r22sdf::NB_IN - fft1d_r22sdf::NBF_IN) >=
              (fft1d_r22sdf::NB_OUT - fft1d_r22sdf::NBF_OUT),
              "fft2d: la salida de la pasada 1 no entra sin perdida en la entrada de la pasada 2");

// El orden de salida (o = t1 * N2 + t2) es el del generador A (F4).
static_assert(corner_turn::ADDR_MODE == 0, "fft2d: el corner_turn tiene que ir con ADDR_MODE = 0");
static_assert(static_cast<long>(corner_turn::NB) == static_cast<long>(fft1d_r22sdf::NB_OUT),
              "fft2d: el corner_turn guarda la salida de la pasada 1 (NB = NB_OUT)");

// Muestra que guarda el corner_turn: la salida de la pasada 1 tal cual (en el
// RTL, {im, re} de 2 * NB_OUT bits; aca, el tipo de la FFT, para que tambien
// corra en modo double).
struct sample_t {
    out_t re {0};
    out_t im {0};
};

using corner_turn_t = corner_turn::corner_turn_model_t<sample_t>;

struct Params {
    fft1d_r22sdf::Params pass1;      // N1 = pass1.n (largo de fila)
    fft1d_r22sdf::Params pass2;      // N2 = pass2.n (filas por bobina)

    Params()
    {
        pass1.n          = FFT2D_N1;
        pass1.scale_mask = FFT2D_SCALE_MASK1;
        pass1.inverse    = (FFT2D_INVERSE != 0);
        pass1.cmul_pipe  = (FFT2D_CMUL_PIPE != 0);
        pass1.tw_dir     = FFT1D_R22SDF_STRINGIFY(FFT2D_TW_DIR1);
        pass1.round_conv = (FFT2D_ROUND_CONV != 0);

        pass2.n          = FFT2D_N2;
        pass2.scale_mask = FFT2D_SCALE_MASK2;
        pass2.inverse    = (FFT2D_INVERSE != 0);
        pass2.cmul_pipe  = (FFT2D_CMUL_PIPE != 0);
        pass2.tw_dir     = FFT1D_R22SDF_STRINGIFY(FFT2D_TW_DIR2);
        pass2.round_conv = (FFT2D_ROUND_CONV != 0);
    }

    int  n1()    const { return pass1.n; }
    int  n2()    const { return pass2.n; }
    long frame() const { return static_cast<long>(pass1.n) * pass2.n; }   // T

    // Ver cabecera. long: con 1024 x 512 entra en int, pero no sobra.
    long latency() const
    {
        const long trig = static_cast<long>(n2() - 1) * n1() + corner_turn::K0;
        return pass1.latency() + trig + corner_turn::LATENCY + 4 + pass2.latency();
    }

    // S1 + S2: la salida es la suma doble por 2^-scale_shift()
    int scale_shift() const { return pass1.scale_shift() + pass2.scale_shift(); }

    void validate() const
    {
        pass1.validate();
        pass2.validate();
        if (frame() > (1L << 30)) {
            throw std::invalid_argument("fft2d: N1 * N2 > 2^30");
        }
        if (n1() != corner_turn::N1 || n2() != corner_turn::N2) {
            throw std::invalid_argument("fft2d: N1 x N2 = " + std::to_string(n1()) + " x " +
                                        std::to_string(n2()) + " distinto del corner_turn compilado (" +
                                        std::to_string(corner_turn::N1) + " x " +
                                        std::to_string(corner_turn::N2) + "): fijarlos con FFT2D_N1 / FFT2D_N2");
        }
    }
};

class fft2d_model final : public rtl::Module {
public:
    /*
     * Ports
     */
    rtl::InPort<bit_t> i_rst;        // sincronico, activo alto
    rtl::InPort<bit_t> i_valid;
    rtl::InPort<in_t>  i_re;
    rtl::InPort<in_t>  i_im;

    rtl::OutPort<bit_t> o_valid;
    rtl::OutPort<bit_t> o_last;      // ultima muestra de la bobina
    rtl::OutPort<out_t> o_re;
    rtl::OutPort<out_t> o_im;
    rtl::OutPort<bit_t> o_err;       // o_err del corner_turn (pulso)

    explicit fft2d_model(const Params& p = Params{})
        : p_(checked(p)),
          core1_(p_.pass1),
          core2_(p_.pass2),
          t_(static_cast<int>(p_.frame()))
    {
    }

    const Params& params()  const { return p_; }
    long          latency() const { return p_.latency(); }

    void connect_clocks(rtl::ClockDomain& clk) override
    {
        core1_.connect_clocks(clk);
        ct_.connect_clocks(clk);
        core2_.connect_clocks(clk);

        clk.add(b1_valid);
        clk.add(b1_data);
        clk.add(b2_valid);
        clk.add(b2_data);
        clk.add(out_count);
    }

    void init() override
    {
        core1_.init();
        ct_.init();
        core2_.init();

        b1_valid.set_initial_value(false);
        b1_data.set_initial_value(sample_t{});
        b2_valid.set_initial_value(false);
        b2_data.set_initial_value(sample_t{});
        out_count.set_initial_value(0);

        i_rst   = bit_t(false);
        o_valid = bit_t(false);
        o_last  = bit_t(false);
        o_re    = out_t(0);
        o_im    = out_t(0);
        o_err   = bit_t(false);
    }

    void combinational() override
    {
        const bit_t rst = i_rst.value();

        // nucleo 1: los puertos de entrada del top
        core1_.i_rst   = rst;
        core1_.i_valid = i_valid.value();
        core1_.i_re    = i_re.value();
        core1_.i_im    = i_im.value();
        core1_.combinational();

        // corner_turn: la frontera 1
        ct_.i_rst   = rst;
        ct_.i_valid = bit_t(b1_valid.o);
        ct_.i_data  = b1_data.o;
        ct_.combinational();

        // nucleo 2: la frontera 2 (out_t -> in_t, exacto: static_assert arriba)
        core2_.i_rst   = rst;
        core2_.i_valid = bit_t(b2_valid.o);
        core2_.i_re    = in_t(b2_data.o.re);
        core2_.i_im    = in_t(b2_data.o.im);
        core2_.combinational();

        const bool v = core2_.o_valid.value().to_bool();
        o_valid = bit_t(v);
        o_last  = bit_t(v && (out_count.o == t_ - 1));
        o_re    = core2_.o_re.value();     // el nucleo ya fuerza 0 con valid = 0
        o_im    = core2_.o_im.value();
        o_err   = ct_.o_err.value();
    }

    void sequential() override
    {
        core1_.sequential();
        ct_.sequential();
        core2_.sequential();

        // frontera 1: la salida del nucleo 1 (ya en 0 sin valid)
        b1_valid.i = core1_.o_valid.value().to_bool();
        b1_data.i  = sample_t{core1_.o_re.value(), core1_.o_im.value()};

        // frontera 2: la salida del corner_turn, en 0 sin valid (su o_data
        // queda quieto entre salidas)
        const bool v2 = ct_.o_valid.value().to_bool();
        b2_valid.i = v2;
        b2_data.i  = v2 ? ct_.o_data.value() : sample_t{};

        // contador de salida
        if (core2_.o_valid.value().to_bool()) {
            out_count.i = (out_count.o == t_ - 1) ? 0 : out_count.o + 1;
        }

        // reset sincronico (los nucleos y el corner_turn lo ven por su puerto)
        if (i_rst.value().to_bool()) {
            b1_valid.i  = false;
            b2_valid.i  = false;
            out_count.i = 0;
        }
    }

private:
    static const Params& checked(const Params& p)
    {
        p.validate();
        return p;
    }

    Params p_;

public:
    // Estado observable (para trazas y tests). Los nucleos son modelos 1D
    // completos (core1_.unit_[0].di_count, etc.); el corner_turn tiene
    // dbg_w_cnt(), dbg_r_cnt(), dbg_w_phase(), ...
    fft1d_r22sdf::fft1d_r22sdf_model core1_;
    corner_turn_t                    ct_;
    fft1d_r22sdf::fft1d_r22sdf_model core2_;

    rtl::Reg<bool>     b1_valid;    // frontera 1: nucleo 1 -> corner_turn
    rtl::Reg<sample_t> b1_data;
    rtl::Reg<bool>     b2_valid;    // frontera 2: corner_turn -> nucleo 2
    rtl::Reg<sample_t> b2_data;
    rtl::Reg<int>      out_count;   // muestra de salida dentro de la bobina

private:
    const int t_;
};

} // namespace fft2d
