`timescale 1ns/1ps
`default_nettype none

/*
 * Parametros del caso, por define desde el JSON (FFT2D_<CLAVE>). Mismos
 * defaults que el RTL y el modelo (fft2d.hpp): 1024 x 512, 20/18/16, 801 / 384,
 * INVERSE = 1, CMUL_PIPE = 1, ROUND_CONV = 1, RD_LAT = 8, K0 = 0. Las mascaras
 * van en DECIMAL en el JSON (el mismo literal vale en C++ y en Verilog).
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
// Sin comillas: STRINGIFY las agrega. run_xsim.tcl los pasa absolutos.
`ifndef FFT2D_TW_DIR1
`define FFT2D_TW_DIR1 ../fft1d_r22sdf/rtl/twiddles/n1024_tw18
`endif
`ifndef FFT2D_TW_DIR2
`define FFT2D_TW_DIR2 ../fft1d_r22sdf/rtl/twiddles/n512_tw18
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

`define STRINGIFY(x) `"x`"

// -----------------------------------------------------------------------------
// fft2d_tb -- testbench del vm para la fft2d.
//
// Reinyecta en el RTL los estimulos que escribio fft2d_tb.cpp (etapa sim) y
// vuelca actual/out_ports/*.dat, que run_regression_vm compara linea a linea
// contra expected/ (todas las lineas, tambien los ciclos sin o_valid):
//
//   <CASE_DIR>/simulation/vectors/stimuli/in_ports/{i_rst,i_valid,i_re,i_im}.dat
//   <CASE_DIR>/simulation/vectors/actual/out_ports/{o_valid,o_last,o_re,o_im,o_err}.dat
//   <CASE_DIR>/simulation/vectors/actual/out_ports/{ct_w_cnt,ct_r_cnt,out_count}.o.dat
//   <CASE_DIR>/simulation/vectors/actual/out_ports.csv   (inspeccion)
//
// Los tres contadores son la plomeria: la muestra que escribe el corner_turn
// (r_w_cnt), la posicion que lee (r_r_cnt) y el contador de o_last.
//
// N_CYCLES (plusarg; run_regression_vm le pasa el del JSON):
//   0   automatico: corre hasta que se acaba i_valid.dat (la cantidad de ciclos
//       que eligio el tb de C++); al final chequea que los otros .dat de entrada
//       tambien se hayan terminado.
//   n   corre n ciclos; si algun .dat tiene menos lineas, $fatal.
//
// Arranque: como el tb de fft1d_r22sdf, un flanco con i_rst = 1 antes del lazo
// (los nucleos tienen registros sin valor inicial); despues del flanco el RTL
// esta en el estado de init() del modelo. El i_rst de los .dat (casos con
// reset a mitad de camino) se aplica como cualquier otra entrada.
//
// Semantica de muestreo (la de los otros tb del vm y la de VectorTraceFiles):
// en el ciclo c la entrada se pone antes del flanco (en el negedge) y la salida
// se lee 1 ns despues del flanco: la linea c tiene la entrada del ciclo c y la
// salida despues del flanco c.
// -----------------------------------------------------------------------------
module fft2d_tb;

    localparam int N1      = `FFT2D_N1;
    localparam int N2      = `FFT2D_N2;
    localparam int NB      = `FFT2D_NB;
    localparam int NBF     = `FFT2D_NBF;
    localparam int NB_TW   = `FFT2D_NB_TW;
    localparam int NBF_TW  = `FFT2D_NBF_TW;
    localparam int NB_IN   = `FFT2D_NB_IN;
    localparam int NBF_IN  = `FFT2D_NBF_IN;
    localparam int NB_OUT  = `FFT2D_NB_OUT;
    localparam int NBF_OUT = `FFT2D_NBF_OUT;

    localparam logic [31:0] SCALE_MASK1 = `FFT2D_SCALE_MASK1;
    localparam logic [31:0] SCALE_MASK2 = `FFT2D_SCALE_MASK2;
    localparam bit          CMUL_PIPE   = `FFT2D_CMUL_PIPE;
    localparam bit          INVERSE     = `FFT2D_INVERSE;
    localparam bit          ROUND_CONV  = `FFT2D_ROUND_CONV;
    localparam int          CT_RD_LAT   = `FFT2D_CT_RD_LAT;
    localparam int          CT_K0       = `FFT2D_CT_K0;
    localparam int          CT_MEM_IMPL = `FFT2D_CT_MEM_IMPL;
    localparam int          CT_CASCADE_HEIGHT = `FFT2D_CT_CASCADE_HEIGHT;

    localparam string TW_DIR1 = `STRINGIFY(`FFT2D_TW_DIR1);
    localparam string TW_DIR2 = `STRINGIFY(`FFT2D_TW_DIR2);

    logic                     i_clock = 1'b0;
    logic                     i_rst   = 1'b0;
    logic                     i_valid = 1'b0;
    logic signed [NB_IN-1:0]  i_re    = '0;
    logic signed [NB_IN-1:0]  i_im    = '0;
    wire                      o_valid;
    wire                      o_last;
    wire                      o_err;
    wire  [2*NB_OUT-1:0]      o_cplx_sample;
    wire  signed [NB_OUT-1:0] o_re = $signed(o_cplx_sample[0      +: NB_OUT]);
    wire  signed [NB_OUT-1:0] o_im = $signed(o_cplx_sample[NB_OUT +: NB_OUT]);

    // ------------------------------------------------------------------- DUT
    fft2d #(
        .N1           (N1),
        .N2           (N2),
        .NB           (NB),
        .NBF          (NBF),
        .TW_DIR1      (TW_DIR1),
        .TW_DIR2      (TW_DIR2),
        .TW_FROM_FILE (1'b1),
        .SCALE_MASK1  (SCALE_MASK1),
        .SCALE_MASK2  (SCALE_MASK2),
        .NB_TW        (NB_TW),
        .NBF_TW       (NBF_TW),
        .NB_IN        (NB_IN),
        .NBF_IN       (NBF_IN),
        .NB_OUT       (NB_OUT),
        .NBF_OUT      (NBF_OUT),
        .CMUL_PIPE    (CMUL_PIPE),
        .INVERSE      (INVERSE),
        .ROUND_CONV   (ROUND_CONV),
        .CT_RD_LAT    (CT_RD_LAT),
        .CT_K0        (CT_K0),
        .CT_MEM_IMPL  (CT_MEM_IMPL),
        .CT_CASCADE_HEIGHT (CT_CASCADE_HEIGHT)
    ) u_dut (
        .i_clock       (i_clock),
        .i_rst         (i_rst),
        .i_valid       (i_valid),
        .i_cplx_sample ({i_im, i_re}),
        .o_valid       (o_valid),
        .o_last        (o_last),
        .o_err         (o_err),
        .o_cplx_sample (o_cplx_sample)
    );

    // -------------------------------------------------------------- clock
    always #5 i_clock = ~i_clock;

    string  case_dir;
    int     n_cycles;
    string  in_dir, act_dir, act_out_dir, act_csv_path, waves_path;

    int     fd__i_rst, fd__i_valid, fd__i_re, fd__i_im;
    int     fd__o_valid, fd__o_last, fd__o_re, fd__o_im, fd__o_err;
    int     fd__ct_w_cnt, fd__ct_r_cnt, fd__out_count, fd__csv;
    longint s__i_rst, s__i_valid, s__i_re, s__i_im;
    int     rc, cycle;
    longint n_out_valid, n_last, n_err;

    initial begin
        if (!$value$plusargs("CASE_DIR=%s", case_dir))
            $fatal(1, "[fft2d_tb] falta plusarg: +CASE_DIR=<path>");
        if (!$value$plusargs("N_CYCLES=%d", n_cycles))
            $fatal(1, "[fft2d_tb] falta plusarg: +N_CYCLES=<value>");
        if (n_cycles < 0)
            $fatal(1, "[fft2d_tb] N_CYCLES invalido=%0d", n_cycles);

        in_dir       = {case_dir, "/simulation/vectors/stimuli/in_ports"};
        act_dir      = {case_dir, "/simulation/vectors/actual"};
        act_out_dir  = {act_dir,  "/out_ports"};
        act_csv_path = {act_dir,  "/out_ports.csv"};

        if ($test$plusargs("WAVES")) begin
            waves_path = {case_dir, "/simulation/waves.vcd"};
            $dumpfile(waves_path);
            $dumpvars(0, fft2d_tb);
            $display("[fft2d_tb] waves: %s", waves_path);
        end

        fd__i_rst   = $fopen({in_dir, "/i_rst.dat"},   "r");
        fd__i_valid = $fopen({in_dir, "/i_valid.dat"}, "r");
        fd__i_re    = $fopen({in_dir, "/i_re.dat"},    "r");
        fd__i_im    = $fopen({in_dir, "/i_im.dat"},    "r");
        if (fd__i_rst == 0 || fd__i_valid == 0 || fd__i_re == 0 || fd__i_im == 0)
            $fatal(1, "[fft2d_tb] no pude abrir algun .dat de estimulo en %s", in_dir);

        fd__o_valid   = $fopen({act_out_dir, "/o_valid.dat"},     "w");
        fd__o_last    = $fopen({act_out_dir, "/o_last.dat"},      "w");
        fd__o_re      = $fopen({act_out_dir, "/o_re.dat"},        "w");
        fd__o_im      = $fopen({act_out_dir, "/o_im.dat"},        "w");
        fd__o_err     = $fopen({act_out_dir, "/o_err.dat"},       "w");
        fd__ct_w_cnt  = $fopen({act_out_dir, "/ct_w_cnt.o.dat"},  "w");
        fd__ct_r_cnt  = $fopen({act_out_dir, "/ct_r_cnt.o.dat"},  "w");
        fd__out_count = $fopen({act_out_dir, "/out_count.o.dat"}, "w");
        fd__csv       = $fopen(act_csv_path, "w");
        if (fd__o_valid == 0 || fd__o_last == 0 || fd__o_re == 0 || fd__o_im == 0 || fd__o_err == 0 ||
            fd__ct_w_cnt == 0 || fd__ct_r_cnt == 0 || fd__out_count == 0 || fd__csv == 0)
            $fatal(1, "[fft2d_tb] no pude abrir salidas en %s", act_out_dir);

        $display("[fft2d_tb] CASE_DIR = %s", case_dir);
        $display("[fft2d_tb] N_CYCLES = %0d%s", n_cycles, (n_cycles == 0) ? " (automatico: hasta el fin de i_valid.dat)" : "");
        $display("[fft2d_tb] N1 = %0d  N2 = %0d  NB = %0d/%0d  TW = %0d/%0d  IN = %0d/%0d  OUT = %0d/%0d",
                 N1, N2, NB, NBF, NB_TW, NBF_TW, NB_IN, NBF_IN, NB_OUT, NBF_OUT);
        $display("[fft2d_tb] SCALE_MASK1 = %0d  SCALE_MASK2 = %0d  CMUL_PIPE = %0d  INVERSE = %0d  ROUND_CONV = %0d",
                 SCALE_MASK1, SCALE_MASK2, CMUL_PIPE, INVERSE, ROUND_CONV);
        $display("[fft2d_tb] CT: RD_LAT = %0d  K0 = %0d  MEM_IMPL = %0d  CASCADE_HEIGHT = %0d",
                 CT_RD_LAT, CT_K0, CT_MEM_IMPL, CT_CASCADE_HEIGHT);
        $display("[fft2d_tb] TW_DIR1 = %s", TW_DIR1);
        $display("[fft2d_tb] TW_DIR2 = %s", TW_DIR2);

        $fwrite(fd__csv, "cycle,o_valid,o_last,o_err,o_re,o_im,ct_w_cnt,ct_r_cnt,out_count\n");

        // ------------------------------------- reset de arranque (= init())
        i_rst = 1'b1;
        @(posedge i_clock);
        @(negedge i_clock);
        i_rst = 1'b0;

        // --------------------------------------------------- lazo por ciclo
        cycle       = 0;
        n_out_valid = 0;
        n_last      = 0;
        n_err       = 0;
        while (n_cycles == 0 || cycle < n_cycles) begin
            rc = $fscanf(fd__i_valid, "%d", s__i_valid);
            if (rc != 1) begin
                if (n_cycles == 0)
                    break;          // fin de los estimulos: modo automatico
                $fatal(1, "[fft2d_tb] i_valid: faltan muestras en cycle=%0d", cycle);
            end
            if ($fscanf(fd__i_rst, "%d", s__i_rst) != 1)
                $fatal(1, "[fft2d_tb] i_rst: faltan muestras en cycle=%0d", cycle);
            if ($fscanf(fd__i_re, "%d", s__i_re) != 1)
                $fatal(1, "[fft2d_tb] i_re: faltan muestras en cycle=%0d", cycle);
            if ($fscanf(fd__i_im, "%d", s__i_im) != 1)
                $fatal(1, "[fft2d_tb] i_im: faltan muestras en cycle=%0d", cycle);

            if (s__i_valid != 0 && s__i_valid != 1)
                $fatal(1, "[fft2d_tb] i_valid = %0d en cycle=%0d", s__i_valid, cycle);
            if (s__i_rst != 0 && s__i_rst != 1)
                $fatal(1, "[fft2d_tb] i_rst = %0d en cycle=%0d", s__i_rst, cycle);

            if (cycle != 0)
                @(negedge i_clock);

            i_rst   = s__i_rst[0];
            i_valid = s__i_valid[0];
            i_re    = s__i_re[NB_IN-1:0];
            i_im    = s__i_im[NB_IN-1:0];

            @(posedge i_clock);
            #1;

            n_out_valid += longint'(o_valid);
            n_last      += longint'(o_last);
            n_err       += longint'(o_err);

            $fwrite(fd__o_valid,   "%0d\n", o_valid);
            $fwrite(fd__o_last,    "%0d\n", o_last);
            $fwrite(fd__o_re,      "%0d\n", o_re);
            $fwrite(fd__o_im,      "%0d\n", o_im);
            $fwrite(fd__o_err,     "%0d\n", o_err);
            $fwrite(fd__ct_w_cnt,  "%0d\n", u_dut.u_ct.r_w_cnt);
            $fwrite(fd__ct_r_cnt,  "%0d\n", u_dut.u_ct.r_r_cnt);
            $fwrite(fd__out_count, "%0d\n", u_dut.r_out_count);
            $fwrite(fd__csv, "%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d\n", cycle + 1, o_valid, o_last, o_err,
                    o_re, o_im, u_dut.u_ct.r_w_cnt, u_dut.u_ct.r_r_cnt, u_dut.r_out_count);

            cycle++;
        end

        // En automatico, los .dat de entrada tienen que terminar juntos.
        if (n_cycles == 0) begin
            if ($fscanf(fd__i_rst, "%d", s__i_rst) == 1 || $fscanf(fd__i_re, "%d", s__i_re) == 1 ||
                $fscanf(fd__i_im, "%d", s__i_im) == 1)
                $fatal(1, "[fft2d_tb] algun .dat de entrada tiene mas lineas que i_valid.dat (%0d)", cycle);
            if (cycle == 0)
                $fatal(1, "[fft2d_tb] i_valid.dat vacio en %s", in_dir);
        end

        $fclose(fd__i_rst);    $fclose(fd__i_valid);  $fclose(fd__i_re);   $fclose(fd__i_im);
        $fclose(fd__o_valid);  $fclose(fd__o_last);   $fclose(fd__o_re);   $fclose(fd__o_im);
        $fclose(fd__o_err);    $fclose(fd__ct_w_cnt); $fclose(fd__ct_r_cnt);
        $fclose(fd__out_count); $fclose(fd__csv);

        // Informativo: la comparacion es la del vm, linea por linea.
        $display("[fft2d_tb] ciclos = %0d, salidas validas = %0d, o_last = %0d, ciclos con o_err = %0d",
                 cycle, n_out_valid, n_last, n_err);
        $display("[fft2d_tb] simulacion completa");
        $finish;
    end

endmodule
`default_nettype wire
