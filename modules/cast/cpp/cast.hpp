#pragma once

#include "rtlsim.hpp"

#include <ap_fixed.h>

#include <type_traits>

namespace cast {

#ifndef CAST_NB_IN
#define CAST_NB_IN 8
#endif

#ifndef CAST_NBF_IN
#define CAST_NBF_IN 5
#endif

#ifndef CAST_NB_OUT
#define CAST_NB_OUT 6
#endif

#ifndef CAST_NBF_OUT
#define CAST_NBF_OUT 4
#endif

#ifndef CAST_ROUND_MODE
#define CAST_ROUND_MODE 1
#endif

#ifndef CAST_ROUND_CONV
#define CAST_ROUND_CONV 0
#endif

enum parameters : int {
    NB_IN      = CAST_NB_IN,
    NBF_IN     = CAST_NBF_IN,
    NB_OUT     = CAST_NB_OUT,
    NBF_OUT    = CAST_NBF_OUT,
    ROUND_MODE = CAST_ROUND_MODE,
    ROUND_CONV = CAST_ROUND_CONV
};

enum localparameters : int {
    NBI_IN  = NB_IN  - NBF_IN,
    NBI_OUT = NB_OUT - NBF_OUT,

    LSB_TO_DROP = NBF_IN - NBF_OUT
};

static_assert(NB_IN > 0, "cast: NB_IN must be positive");
static_assert(NB_OUT > 0, "cast: NB_OUT must be positive");

static_assert(NBF_IN >= 0, "cast: NBF_IN must be non-negative");
static_assert(NBF_OUT >= 0, "cast: NBF_OUT must be non-negative");

static_assert(NBF_IN <= NB_IN, "cast: NBF_IN must be <= NB_IN");
static_assert(NBF_OUT <= NB_OUT, "cast: NBF_OUT must be <= NB_OUT");

/*
 * Same restriction as the RTL (gen_err_frac, double $fatal):
 *
 *   if (LSB_TO_DROP < 0)
 *       unsupported parameter set: NBF_IN < NBF_OUT
 *
 * The RTL does not shift left: without the guard it gave a silently wrong
 * value. If later the RTL supports fractional expansion, both guards go.
 */
static_assert(
    LSB_TO_DROP >= 0,
    "cast: unsupported parameter set: NBF_IN < NBF_OUT"
);

/*
 * Same guard as the RTL: ROUND_CONV only changes how ties are broken.
 */
static_assert(
    ROUND_CONV == 0 || ROUND_MODE != 0,
    "cast: ROUND_CONV = 1 needs ROUND_MODE = 1"
);

/*
 * Same guard as the RTL: its internal word has NB_IN + 2 bits, so with
 * NB_OUT > NB_IN + 2 the upper output bits are X. ap_fixed would just
 * sign-extend; the model rejects it so both sides accept the same set.
 */
static_assert(
    NB_OUT <= NB_IN + 2,
    "cast: NB_OUT > NB_IN + 2 is not supported (the RTL gives X in the upper bits)"
);

/*
 * Input fixed-point type.
 *
 * Default ap_fixed quantization/overflow is enough for the input type because
 * this type represents the already-quantized input word.
 */
using in_t = ap_fixed<NB_IN, NBI_IN>;

/*
 * Output fixed-point type.
 *
 * ROUND_MODE = 0:
 *   truncation + saturation
 *
 * ROUND_MODE = 1, ROUND_CONV = 0:
 *   rounding (ties up, half-up) + saturation
 *
 * ROUND_MODE = 1, ROUND_CONV = 1:
 *   convergent rounding (ties to even) + saturation
 *
 * The output type itself encodes the quantization and overflow policy.
 */
using out_trunc_t = ap_fixed<NB_OUT, NBI_OUT, AP_TRN, AP_SAT>;
using out_round_t = ap_fixed<NB_OUT, NBI_OUT, AP_RND, AP_SAT>;
using out_conv_t  = ap_fixed<NB_OUT, NBI_OUT, AP_RND_CONV, AP_SAT>;

using out_t = typename std::conditional<
    (ROUND_MODE != 0),
    typename std::conditional<(ROUND_CONV != 0), out_conv_t, out_round_t>::type,
    out_trunc_t
>::type;

class cast_model final : public rtl::Module {
public:
    rtl::InPort<in_t>   i_word;
    rtl::OutPort<out_t> o_word;

    void connect_clocks(rtl::ClockDomain& clk) override;
    void init() override;
    void combinational() override;
    void sequential() override;
};

} // namespace cast