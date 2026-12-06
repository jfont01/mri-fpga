`timescale 1ns/1ps
`default_nettype none

/*
 * Parametros del caso, por define desde el JSON (CORNER_TURN_<CLAVE>). Mismos
 * defaults que el RTL y el modelo (corner_turn.hpp).
 */
`ifndef CORNER_TURN_N1
`define CORNER_TURN_N1 1024
`endif
`ifndef CORNER_TURN_N2
`define CORNER_TURN_N2 512
`endif
`ifndef CORNER_TURN_NB
`define CORNER_TURN_NB 16
`endif
`ifndef CORNER_TURN_RD_LAT
`define CORNER_TURN_RD_LAT 8
`endif
`ifndef CORNER_TURN_K0
`define CORNER_TURN_K0 0
`endif
`ifndef CORNER_TURN_ADDR_MODE
`define CORNER_TURN_ADDR_MODE 0
`endif
`ifndef CORNER_TURN_MEM_IMPL
`define CORNER_TURN_MEM_IMPL 0
`endif
`ifndef CORNER_TURN_CASCADE_HEIGHT
`define CORNER_TURN_CASCADE_HEIGHT 0
`endif

// -----------------------------------------------------------------------------
// corner_turn_tb -- testbench del vm para corner_turn.
//
// Reinyecta en el RTL los estimulos que escribio corner_turn_tb.cpp (etapa sim)
// y vuelca actual/out_ports/{o_valid,o_last,o_err,o_data}.dat, que
// run_regression_vm compara linea a linea contra expected/ (todas las lineas:
// los ciclos sin o_valid tambien, asi que o_data quieto entre salidas queda
// verificado):
//
//   <CASE_DIR>/simulation/vectors/stimuli/in_ports/{i_rst,i_valid,i_data}.dat
//   <CASE_DIR>/simulation/vectors/actual/out_ports/{o_valid,o_last,o_err,o_data}.dat
//   <CASE_DIR>/simulation/vectors/actual/out_ports.csv   (inspeccion)
//
// N_CYCLES (plusarg; run_regression_vm le pasa el del JSON):
//   0   automatico: corre hasta que se acaba i_valid.dat (la cantidad de ciclos
//       que eligio el tb de C++); al final chequea que los otros .dat de entrada
//       tambien se hayan terminado.
//   n   corre n ciclos; si algun .dat tiene menos lineas, $fatal.
//
// Semantica de muestreo (la de los otros tb del vm y la de VectorTraceFiles):
// en el ciclo c la entrada se pone antes del flanco (en el negedge) y la salida
// se lee 1 ns despues del flanco: la linea c tiene la entrada del ciclo c y la
// salida despues del flanco c. Los registros del DUT arrancan en 0 (valores
// iniciales), igual que init() del modelo; el estimulo empieza con i_rst.
//
// Las entradas se leen como longint (los .dat son enteros sin signo en decimal)
// y se chequea que entren en 2*NB bits.
// -----------------------------------------------------------------------------
module corner_turn_tb;

    localparam int N1             = `CORNER_TURN_N1;
    localparam int N2             = `CORNER_TURN_N2;
    localparam int NB             = `CORNER_TURN_NB;
    localparam int RD_LAT         = `CORNER_TURN_RD_LAT;
    localparam int K0             = `CORNER_TURN_K0;
    localparam int ADDR_MODE      = `CORNER_TURN_ADDR_MODE;
    localparam int MEM_IMPL       = `CORNER_TURN_MEM_IMPL;
    localparam int CASCADE_HEIGHT = `CORNER_TURN_CASCADE_HEIGHT;
    localparam int NB_SAMPLE      = 2 * NB;

    localparam longint D_MAX = (longint'(1) <<< NB_SAMPLE) - 1;

    logic                  i_clock = 1'b0;
    logic                  i_rst   = 1'b0;
    logic                  i_valid = 1'b0;
    logic [NB_SAMPLE-1:0]  i_data  = '0;
    wire                   o_valid;
    wire                   o_last;
    wire                   o_err;
    wire  [NB_SAMPLE-1:0]  o_data;

    // ------------------------------------------------------------------- DUT
    corner_turn #(
        .N1             (N1),
        .N2             (N2),
        .NB             (NB),
        .RD_LAT         (RD_LAT),
        .K0             (K0),
        .ADDR_MODE      (ADDR_MODE),
        .MEM_IMPL       (MEM_IMPL),
        .CASCADE_HEIGHT (CASCADE_HEIGHT)
    ) u_dut (
        .i_clock (i_clock),
        .i_rst   (i_rst),
        .i_valid (i_valid),
        .i_data  (i_data),
        .o_valid (o_valid),
        .o_last  (o_last),
        .o_err   (o_err),
        .o_data  (o_data)
    );

    // -------------------------------------------------------------- clock
    always #5 i_clock = ~i_clock;

    string  case_dir;
    int     n_cycles;
    string  in_dir, act_dir, act_out_dir, act_csv_path, waves_path;

    int     fd__i_rst, fd__i_valid, fd__i_data;
    int     fd__o_valid, fd__o_last, fd__o_err, fd__o_data, fd__csv;
    longint s__i_rst, s__i_valid, s__i_data;
    int     rc, cycle;
    longint n_in_valid, n_out_valid, n_err;

    initial begin
        if (!$value$plusargs("CASE_DIR=%s", case_dir))
            $fatal(1, "[corner_turn_tb] falta plusarg: +CASE_DIR=<path>");
        if (!$value$plusargs("N_CYCLES=%d", n_cycles))
            $fatal(1, "[corner_turn_tb] falta plusarg: +N_CYCLES=<value>");
        if (n_cycles < 0)
            $fatal(1, "[corner_turn_tb] N_CYCLES invalido=%0d", n_cycles);

        in_dir       = {case_dir, "/simulation/vectors/stimuli/in_ports"};
        act_dir      = {case_dir, "/simulation/vectors/actual"};
        act_out_dir  = {act_dir,  "/out_ports"};
        act_csv_path = {act_dir,  "/out_ports.csv"};

        if ($test$plusargs("WAVES")) begin
            waves_path = {case_dir, "/simulation/waves.vcd"};
            $dumpfile(waves_path);
            $dumpvars(0, corner_turn_tb);
            $display("[corner_turn_tb] waves: %s", waves_path);
        end

        fd__i_rst   = $fopen({in_dir, "/i_rst.dat"},   "r");
        fd__i_valid = $fopen({in_dir, "/i_valid.dat"}, "r");
        fd__i_data  = $fopen({in_dir, "/i_data.dat"},  "r");
        if (fd__i_rst == 0 || fd__i_valid == 0 || fd__i_data == 0)
            $fatal(1, "[corner_turn_tb] no pude abrir algun .dat de estimulo en %s", in_dir);

        fd__o_valid = $fopen({act_out_dir, "/o_valid.dat"}, "w");
        fd__o_last  = $fopen({act_out_dir, "/o_last.dat"},  "w");
        fd__o_err   = $fopen({act_out_dir, "/o_err.dat"},   "w");
        fd__o_data  = $fopen({act_out_dir, "/o_data.dat"},  "w");
        fd__csv     = $fopen(act_csv_path, "w");
        if (fd__o_valid == 0 || fd__o_last == 0 || fd__o_err == 0 || fd__o_data == 0 || fd__csv == 0)
            $fatal(1, "[corner_turn_tb] no pude abrir salidas en %s", act_out_dir);

        $display("[corner_turn_tb] CASE_DIR = %s", case_dir);
        $display("[corner_turn_tb] N_CYCLES = %0d%s", n_cycles, (n_cycles == 0) ? " (automatico: hasta el fin de i_valid.dat)" : "");
        $display("[corner_turn_tb] N1 = %0d  N2 = %0d  NB = %0d  RD_LAT = %0d  K0 = %0d  ADDR_MODE = %0d  MEM_IMPL = %0d  CASCADE_HEIGHT = %0d  PERIOD = %0d",
                 N1, N2, NB, RD_LAT, K0, ADDR_MODE, MEM_IMPL, CASCADE_HEIGHT, u_dut.PERIOD);

        $fwrite(fd__csv, "cycle,o_valid,o_last,o_err,o_data\n");

        // --------------------------------------------------- lazo por ciclo
        cycle       = 0;
        n_in_valid  = 0;
        n_out_valid = 0;
        n_err       = 0;
        while (n_cycles == 0 || cycle < n_cycles) begin
            rc = $fscanf(fd__i_valid, "%d", s__i_valid);
            if (rc != 1) begin
                if (n_cycles == 0)
                    break;          // fin de los estimulos: modo automatico
                $fatal(1, "[corner_turn_tb] i_valid: faltan muestras en cycle=%0d", cycle);
            end
            if ($fscanf(fd__i_rst, "%d", s__i_rst) != 1)
                $fatal(1, "[corner_turn_tb] i_rst: faltan muestras en cycle=%0d", cycle);
            if ($fscanf(fd__i_data, "%d", s__i_data) != 1)
                $fatal(1, "[corner_turn_tb] i_data: faltan muestras en cycle=%0d", cycle);

            if (s__i_valid != 0 && s__i_valid != 1)
                $fatal(1, "[corner_turn_tb] i_valid = %0d en cycle=%0d", s__i_valid, cycle);
            if (s__i_rst != 0 && s__i_rst != 1)
                $fatal(1, "[corner_turn_tb] i_rst = %0d en cycle=%0d", s__i_rst, cycle);
            if (s__i_data < 0 || s__i_data > D_MAX)
                $fatal(1, "[corner_turn_tb] i_data = %0d no entra en 2*NB = %0d bits en cycle=%0d",
                       s__i_data, NB_SAMPLE, cycle);

            if (cycle != 0)
                @(negedge i_clock);

            i_rst   = s__i_rst[0];
            i_valid = s__i_valid[0];
            i_data  = s__i_data[NB_SAMPLE-1:0];

            @(posedge i_clock);
            #1;

            n_in_valid  += longint'(i_valid);
            n_out_valid += longint'(o_valid);
            n_err       += longint'(o_err);

            $fwrite(fd__o_valid, "%0d\n", o_valid);
            $fwrite(fd__o_last,  "%0d\n", o_last);
            $fwrite(fd__o_err,   "%0d\n", o_err);
            $fwrite(fd__o_data,  "%0d\n", o_data);
            $fwrite(fd__csv, "%0d,%0d,%0d,%0d,%0d\n", cycle + 1, o_valid, o_last, o_err, o_data);

            cycle++;
        end

        // En automatico, los tres .dat de entrada tienen que terminar juntos.
        if (n_cycles == 0) begin
            if ($fscanf(fd__i_rst, "%d", s__i_rst) == 1 || $fscanf(fd__i_data, "%d", s__i_data) == 1)
                $fatal(1, "[corner_turn_tb] i_rst.dat o i_data.dat tienen mas lineas que i_valid.dat (%0d)", cycle);
            if (cycle == 0)
                $fatal(1, "[corner_turn_tb] i_valid.dat vacio en %s", in_dir);
        end

        $fclose(fd__i_rst);   $fclose(fd__i_valid); $fclose(fd__i_data);
        $fclose(fd__o_valid); $fclose(fd__o_last);  $fclose(fd__o_err);
        $fclose(fd__o_data);  $fclose(fd__csv);

        // Informativo: la comparacion es la del vm, linea por linea.
        $display("[corner_turn_tb] ciclos = %0d, entradas validas = %0d, salidas validas = %0d, ciclos con o_err = %0d",
                 cycle, n_in_valid, n_out_valid, n_err);
        $display("[corner_turn_tb] simulacion completa");
        $finish;
    end

endmodule
`default_nettype wire
