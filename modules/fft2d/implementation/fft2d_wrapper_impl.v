`timescale 1ns/1ps
`default_nettype none
`ifndef FFT2D_WRAPPER_IMPL_V
`define FFT2D_WRAPPER_IMPL_V
`include "fft2d.v"

/*
 * Parametros: mismos defines y defaults que el RTL, el modelo y el tb.sv. Un caso
 * del JSON que no los menciona sintetiza la configuracion de produccion: 1024 x 512,
 * 20/18/16, mascaras 801 / 384, INVERSE = 1, CMUL_PIPE = 1, ROUND_CONV = 1,
 * corner_turn con RD_LAT = 8, K0 = 0, memoria inferida y cascadas de 16 URAM.
 */
`ifndef FFT2D_N1
`define FFT2D_N1 1024
`endif
`ifndef FFT2D_N2
`define FFT2D_N2 512
`endif
`ifndef FFT2D_NB
`define FFT2D_NB 20
`endif
`ifndef FFT2D_NBF
`define FFT2D_NBF (`FFT2D_NB - 1)
`endif
`ifndef FFT2D_NB_TW
`define FFT2D_NB_TW 18
`endif
`ifndef FFT2D_NBF_TW
`define FFT2D_NBF_TW (`FFT2D_NB_TW - (`FFT2D_NB - `FFT2D_NBF))
`endif
`ifndef FFT2D_NB_IN
`define FFT2D_NB_IN 16
`endif
`ifndef FFT2D_NBF_IN
`define FFT2D_NBF_IN (`FFT2D_NB_IN - (`FFT2D_NB - `FFT2D_NBF))
`endif
`ifndef FFT2D_NB_OUT
`define FFT2D_NB_OUT 16
`endif
`ifndef FFT2D_NBF_OUT
`define FFT2D_NBF_OUT (`FFT2D_NB_OUT - (`FFT2D_NB - `FFT2D_NBF))
`endif
`ifndef FFT2D_SCALE_MASK1
`define FFT2D_SCALE_MASK1 801
`endif
`ifndef FFT2D_SCALE_MASK2
`define FFT2D_SCALE_MASK2 384
`endif
// Sin comillas: STRINGIFY las agrega. Relativos a fft1d_r22sdf/rtl (Vivado busca
// los .mem del $readmemh junto al fuente que lo llama, fft1d_r22sdf_unit.v).
`ifndef FFT2D_TW_DIR1
`define FFT2D_TW_DIR1 twiddles/n1024_tw18
`endif
`ifndef FFT2D_TW_DIR2
`define FFT2D_TW_DIR2 twiddles/n512_tw18
`endif
`ifndef FFT2D_CMUL_PIPE
`define FFT2D_CMUL_PIPE 1
`endif
`ifndef FFT2D_INVERSE
`define FFT2D_INVERSE 1
`endif
`ifndef FFT2D_ROUND_CONV
`define FFT2D_ROUND_CONV 1
`endif
`ifndef FFT2D_CT_RD_LAT
`define FFT2D_CT_RD_LAT 8
`endif
`ifndef FFT2D_CT_K0
`define FFT2D_CT_K0 0
`endif
`ifndef FFT2D_CT_MEM_IMPL
`define FFT2D_CT_MEM_IMPL 0
`endif
`ifndef FFT2D_CT_CASCADE_HEIGHT
`define FFT2D_CT_CASCADE_HEIGHT 16
`endif

`define FFT2D_STRINGIFY(x) `"x`"

// -----------------------------------------------------------------------------
// fft2d_wrapper_impl (copia de fft2d_wrapper_synth; solo cambia el nombre del top)
//
// Como los arneses del nucleo FFT y del corner_turn: se registran las entradas y
// las salidas para aislar los tramos IBUF -> primer registro y ultimo registro ->
// OBUF (sin set_input_delay / set_output_delay no estan restringidos). Asi el WNS
// es el de los caminos internos de los dos nucleos, del corner_turn y de los
// registros de frontera entre ellos.
//
// Pines: reloj, i_rst, i_valid y 2*NB_IN de entrada; o_valid, o_last, o_err y
// 2*NB_OUT de salida. Con 16 + 16 bits, 35 + 35 = 70 de los 186 de I/O de la PL
// del XCK26 en el SFVC784 (H34).
//
// Lo que tiene que dar con los defaults: 64 URAM (corner_turn) y 32 DSP (16 por
// nucleo, H-cmul). Menos DSP quiere decir que alguna ROM de twiddles no cargo y
// Vivado la propago como constante.
// -----------------------------------------------------------------------------
module fft2d_wrapper_impl #(
    parameter int          N1           = `FFT2D_N1,
    parameter int          N2           = `FFT2D_N2,
    parameter int          NB           = `FFT2D_NB,
    parameter int          NBF          = `FFT2D_NBF,
    parameter int          NB_TW        = `FFT2D_NB_TW,
    parameter int          NBF_TW       = `FFT2D_NBF_TW,
    parameter int          NB_IN        = `FFT2D_NB_IN,
    parameter int          NBF_IN       = `FFT2D_NBF_IN,
    parameter int          NB_OUT       = `FFT2D_NB_OUT,
    parameter int          NBF_OUT      = `FFT2D_NBF_OUT,
    parameter logic [31:0] SCALE_MASK1  = `FFT2D_SCALE_MASK1,
    parameter logic [31:0] SCALE_MASK2  = `FFT2D_SCALE_MASK2,
    parameter bit          CMUL_PIPE    = `FFT2D_CMUL_PIPE,
    parameter bit          INVERSE      = `FFT2D_INVERSE,
    parameter bit          ROUND_CONV   = `FFT2D_ROUND_CONV,
    parameter int          CT_RD_LAT    = `FFT2D_CT_RD_LAT,
    parameter int          CT_K0        = `FFT2D_CT_K0,
    parameter int          CT_MEM_IMPL  = `FFT2D_CT_MEM_IMPL,
    parameter int          CT_CASCADE_HEIGHT = `FFT2D_CT_CASCADE_HEIGHT
)(
    input  wire                 i_clock,
    input  wire                 i_rst,
    input  wire                 i_valid,
    input  wire [2*NB_IN-1:0]   i_cplx_sample,
    output wire                 o_valid,
    output wire                 o_last,
    output wire                 o_err,
    output wire [2*NB_OUT-1:0]  o_cplx_sample
);

    localparam string TW_DIR1 = `FFT2D_STRINGIFY(`FFT2D_TW_DIR1);
    localparam string TW_DIR2 = `FFT2D_STRINGIFY(`FFT2D_TW_DIR2);

    // -------------------------------------------------- registros de entrada
    reg                r_rst   = 1'b1;
    reg                r_valid = 1'b0;
    reg [2*NB_IN-1:0]  r_data  = '0;

    always @(posedge i_clock) begin
        r_rst   <= i_rst;
        r_valid <= i_valid;
        r_data  <= i_cplx_sample;
    end

    // --------------------------------------------------------------- DUT
    wire                w_o_valid, w_o_last, w_o_err;
    wire [2*NB_OUT-1:0] w_o_data;

    fft2d #(
        .N1                (N1),
        .N2                (N2),
        .NB                (NB),
        .NBF               (NBF),
        .TW_DIR1           (TW_DIR1),
        .TW_DIR2           (TW_DIR2),
        .TW_FROM_FILE      (1'b1),
        .SCALE_MASK1       (SCALE_MASK1),
        .SCALE_MASK2       (SCALE_MASK2),
        .NB_TW             (NB_TW),
        .NBF_TW            (NBF_TW),
        .NB_IN             (NB_IN),
        .NBF_IN            (NBF_IN),
        .NB_OUT            (NB_OUT),
        .NBF_OUT           (NBF_OUT),
        .CMUL_PIPE         (CMUL_PIPE),
        .INVERSE           (INVERSE),
        .ROUND_CONV        (ROUND_CONV),
        .CT_RD_LAT         (CT_RD_LAT),
        .CT_K0             (CT_K0),
        .CT_MEM_IMPL       (CT_MEM_IMPL),
        .CT_CASCADE_HEIGHT (CT_CASCADE_HEIGHT)
    ) u_dut (
        .i_clock       (i_clock),
        .i_rst         (r_rst),
        .i_valid       (r_valid),
        .i_cplx_sample (r_data),
        .o_valid       (w_o_valid),
        .o_last        (w_o_last),
        .o_err         (w_o_err),
        .o_cplx_sample (w_o_data)
    );

    // -------------------------------------------------- registros de salida
    reg                r_o_valid = 1'b0;
    reg                r_o_last  = 1'b0;
    reg                r_o_err   = 1'b0;
    reg [2*NB_OUT-1:0] r_o_data  = '0;

    always @(posedge i_clock) begin
        r_o_valid <= w_o_valid;
        r_o_last  <= w_o_last;
        r_o_err   <= w_o_err;
        r_o_data  <= w_o_data;
    end

    assign o_valid       = r_o_valid;
    assign o_last        = r_o_last;
    assign o_err         = r_o_err;
    assign o_cplx_sample = r_o_data;

endmodule
`endif
`default_nettype wire
