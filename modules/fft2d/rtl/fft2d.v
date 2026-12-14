`timescale 1ns/1ps
`default_nettype none
`ifndef FFT2D_V
`define FFT2D_V
`include "fft1d_r22sdf.v"
`include "corner_turn.v"
// -----------------------------------------------------------------------------
// fft2d -- IFFT 2D por bobina: dos nucleos fft1d_r22sdf (uno por pasada) y el
// corner-turn in situ en URAM entre los dos (doc/diseno_fft2d.md F1-F6, plan
// seccion 9, paso 4). Especificacion ciclo a ciclo: cpp/fft2d.hpp (el vm los
// compara linea a linea).
//
//   i_* -> nucleo 1 (N1, pasada 1 sobre r) -> registro -> corner_turn
//       -> registro -> nucleo 2 (N2, pasada 2 sobre k') -> o_*
//
// Entrada por bobina: N2 filas k' de N1 muestras r, cada fila SIN huecos (el
// nucleo SDF lo exige; entre filas puede haber huecos). Salida: muestra
// o = t1 * N2 + t2 de la bobina = A[p = br(t2), x = br(t1)] (bit-reversed en
// los dos ejes), una por ciclo y sin huecos dentro de la bobina, con
//
//   A = 2^-(S1+S2) * sum_{k', r} K[k', r] e^{+j2pi(r x / N1 + k' p / N2)}
//
// (INVERSE = 1). o_last marca la ultima muestra de cada bobina.
//
// Registros de frontera (valid + dato) entre el nucleo 1 y el corner_turn y
// entre el corner_turn y el nucleo 2: cortan las rutas entre la columna de URAM
// y los DSP. El segundo pone el dato en 0 cuando no hay valid (el nucleo 2 ve
// ceros en los huecos, como con el nucleo 1 a la salida).
//
// Latencia hasta el primer o_valid (convencion de la FFT: la muestra 0 entra
// antes del flanco 0; cada conexion entre modulos suma 1):
//
//   L2D = L1 + (N2 - 1) * N1 + CT_K0 + (CT_RD_LAT + 2) + 4 + L2
//       = 1040 + 523264 + 0 + 10 + 4 + 527 = 524845 con 1024 x 512
//
// o_err: el pulso del corner_turn (lectura vieja o disparo con el lector
// ocupado). Con la entrada de la fft2d no puede prenderse (el nucleo 1 entrega
// filas contiguas a <= 1 muestra por ciclo); queda para el registro de estado.
//
// i_rst: sincronico, activo alto. Va a los dos nucleos y al corner_turn y
// borra los valid de las fronteras y el contador de salida; los datos de las
// fronteras no se resetean. Despues del reset la fft2d arranca como recien
// configurada (el generador del corner_turn vuelve a la fase 0).
//
// Formatos: los de fft1d_r22sdf, comunes a los dos nucleos (datapath NB/NBF,
// twiddles NB_TW, puertos NB_IN y NB_OUT). El corner_turn guarda la salida de
// la pasada 1 (2 * NB_OUT bits, NB_OUT par) y la pasada 2 la toma en Q(NB_IN):
// la conversion solo ensancha (cableado), y una guarda corta si perderia bits.
//
// Los parametros nuevos van al final (instancias posicionales).
// -----------------------------------------------------------------------------
module fft2d #(
  parameter int    N1          = 1024,                // pasada 1: largo de fila (readout)
  parameter int    N2          = 512,                 // pasada 2: filas por bobina (phase-encode)
  parameter int    NB          = 20,                  // datapath de los nucleos
  parameter int    NBF         = NB - 1,
  parameter        TW_DIR1     = "twiddles/n1024_tw18",
  parameter        TW_DIR2     = "twiddles/n512_tw18",
  parameter bit    TW_FROM_FILE = 1'b1,
  parameter logic [31:0] SCALE_MASK1 = 32'd801,        // provisorias (bitacora 4.8)
  parameter logic [31:0] SCALE_MASK2 = 32'd384,
  parameter int    NB_TW       = 18,
  parameter int    NBF_TW      = NB_TW  - (NB - NBF),
  parameter int    NB_IN       = 16,
  parameter int    NBF_IN      = NB_IN  - (NB - NBF),
  parameter int    NB_OUT      = 16,
  parameter int    NBF_OUT     = NB_OUT - (NB - NBF),
  parameter bit    CMUL_PIPE   = 1'b1,
  parameter bit    INVERSE     = 1'b1,
  parameter bit    ROUND_CONV  = 1'b1,
  parameter int    CT_RD_LAT   = 8,                   // corner_turn: etapas de lectura (F6)
  parameter int    CT_K0       = 0,                   // corner_turn: muestra de disparo de la ultima fila
  parameter int    CT_MEM_IMPL = 0,                   // corner_turn: 0 inferida, 1 xpm_memory
  parameter int    CT_CASCADE_HEIGHT = 16             // corner_turn: 4 cadenas de 16 URAM (H40)
)(
  input  wire                 i_clock,
  input  wire                 i_rst,          // sincronico, activo alto
  input  wire                 i_valid,
  input  wire [2*NB_IN-1:0]   i_cplx_sample,  // {im, re}
  output wire                 o_valid,
  output wire                 o_last,         // ultima muestra de la bobina
  output wire                 o_err,          // pulso del corner_turn
  output wire [2*NB_OUT-1:0]  o_cplx_sample   // {im, re}, 0 sin o_valid
);

  localparam int LOG2_T = $clog2(N1) + $clog2(N2);
  localparam int SH_2   = NBF_IN - NBF_OUT;   // salida de la pasada 1 -> entrada de la pasada 2

  // ------------------------------------------------- chequeo de parametros
  // Doble $fatal: el de elaboracion lo respetan Vivado y XSim; iverilog lo
  // ignora en silencio, asi que el del initial lo hace cortar en tiempo 0. Los
  // de N, NB y formatos de cada nucleo y del corner_turn estan en sus modulos.
  `ifndef __SYNTHESIS__
    generate
      if (NBF_IN < NBF_OUT || (NB_IN - NBF_IN) < (NB_OUT - NBF_OUT)) begin : g_err_pass2
        $fatal(1, "fft2d: la salida de la pasada 1 Q(%0d,%0d) no entra sin perdida en la entrada de la pasada 2 Q(%0d,%0d)", NB_OUT, NBF_OUT, NB_IN, NBF_IN);
        initial $fatal(1, "fft2d: la salida de la pasada 1 Q(%0d,%0d) no entra sin perdida en la entrada de la pasada 2 Q(%0d,%0d)", NB_OUT, NBF_OUT, NB_IN, NBF_IN);
      end
    endgenerate
  `endif // __SYNTHESIS__

  // ============================================================ pasada 1
  wire                w_c1_valid;
  wire [2*NB_OUT-1:0] w_c1_data;

  fft1d_r22sdf #(
    .N            (N1),
    .NB           (NB),
    .NBF          (NBF),
    .TW_DIR       (TW_DIR1),
    .TW_FROM_FILE (TW_FROM_FILE),
    .SCALE_MASK   (SCALE_MASK1),
    .NB_TW        (NB_TW),
    .NBF_TW       (NBF_TW),
    .NB_IN        (NB_IN),
    .NBF_IN       (NBF_IN),
    .NB_OUT       (NB_OUT),
    .NBF_OUT      (NBF_OUT),
    .CMUL_PIPE    (CMUL_PIPE),
    .INVERSE      (INVERSE),
    .ROUND_CONV   (ROUND_CONV)
  ) u_pass1 (
    .i_clock       (i_clock),
    .i_rst         (i_rst),
    .i_valid       (i_valid),
    .i_cplx_sample (i_cplx_sample),
    .o_valid       (w_c1_valid),
    .o_last        (),                // fin de fila: no se usa
    .o_cplx_sample (w_c1_data)        // ya en 0 sin valid
  );

  // ------------------------------------------- frontera 1: nucleo 1 -> CT
  reg                r_b1_valid = 1'b0;
  reg [2*NB_OUT-1:0] r_b1_data  = '0;
  always @(posedge i_clock) begin
    if (i_rst) r_b1_valid <= 1'b0;
    else       r_b1_valid <= w_c1_valid;
    r_b1_data <= w_c1_data;
  end

  // ========================================================= corner-turn
  wire                w_ct_valid, w_ct_err;
  wire [2*NB_OUT-1:0] w_ct_data;

  corner_turn #(
    .N1             (N1),
    .N2             (N2),
    .NB             (NB_OUT),
    .RD_LAT         (CT_RD_LAT),
    .K0             (CT_K0),
    .ADDR_MODE      (0),              // generador A (F4): el orden de salida de arriba
    .MEM_IMPL       (CT_MEM_IMPL),
    .CASCADE_HEIGHT (CT_CASCADE_HEIGHT)
  ) u_ct (
    .i_clock (i_clock),
    .i_rst   (i_rst),
    .i_valid (r_b1_valid),
    .i_data  (r_b1_data),
    .o_valid (w_ct_valid),
    .o_last  (),                      // = o_last de la fft2d corrido L2 + 1 ciclos; se recuenta abajo
    .o_err   (w_ct_err),
    .o_data  (w_ct_data)
  );

  // ------------------------------------------- frontera 2: CT -> nucleo 2
  reg                r_b2_valid = 1'b0;
  reg [2*NB_OUT-1:0] r_b2_data  = '0;
  always @(posedge i_clock) begin
    if (i_rst) r_b2_valid <= 1'b0;
    else       r_b2_valid <= w_ct_valid;
    r_b2_data <= w_ct_valid ? w_ct_data : '0;
  end

  // Q(NB_OUT, NBF_OUT) -> Q(NB_IN, NBF_IN): solo ensancha (ceros abajo,
  // extension de signo arriba). Con los defaults (16/15 y 16/15) es cableado.
  wire signed [NB_OUT-1:0] w_b2_re = $signed(r_b2_data[0      +: NB_OUT]);
  wire signed [NB_OUT-1:0] w_b2_im = $signed(r_b2_data[NB_OUT +: NB_OUT]);
  wire signed [NB_IN-1:0]  w_c2_re = NB_IN'(w_b2_re) <<< SH_2;
  wire signed [NB_IN-1:0]  w_c2_im = NB_IN'(w_b2_im) <<< SH_2;

  // ============================================================ pasada 2
  wire w_c2_valid;

  fft1d_r22sdf #(
    .N            (N2),
    .NB           (NB),
    .NBF          (NBF),
    .TW_DIR       (TW_DIR2),
    .TW_FROM_FILE (TW_FROM_FILE),
    .SCALE_MASK   (SCALE_MASK2),
    .NB_TW        (NB_TW),
    .NBF_TW       (NBF_TW),
    .NB_IN        (NB_IN),
    .NBF_IN       (NBF_IN),
    .NB_OUT       (NB_OUT),
    .NBF_OUT      (NBF_OUT),
    .CMUL_PIPE    (CMUL_PIPE),
    .INVERSE      (INVERSE),
    .ROUND_CONV   (ROUND_CONV)
  ) u_pass2 (
    .i_clock       (i_clock),
    .i_rst         (i_rst),
    .i_valid       (r_b2_valid),
    .i_cplx_sample ({w_c2_im, w_c2_re}),
    .o_valid       (w_c2_valid),
    .o_last        (),                // fin de columna: no se usa
    .o_cplx_sample (o_cplx_sample)    // ya en 0 sin valid
  );

  // ------------------------------------------------- o_last por bobina
  reg [LOG2_T-1:0] r_out_count = '0;
  always @(posedge i_clock) begin
    if (i_rst)           r_out_count <= '0;
    else if (w_c2_valid) r_out_count <= r_out_count + 1'b1;   // T = 2^LOG2_T: da la vuelta solo
  end

  assign o_valid = w_c2_valid;
  assign o_last  = w_c2_valid && (r_out_count == LOG2_T'((1 << LOG2_T) - 1));
  assign o_err   = w_ct_err;

endmodule
`endif
`default_nettype wire
