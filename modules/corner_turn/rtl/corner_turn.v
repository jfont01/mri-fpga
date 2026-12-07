`timescale 1ns/1ps
`default_nettype none
`ifndef CORNER_TURN_V
`define CORNER_TURN_V
// -----------------------------------------------------------------------------
// corner_turn -- corner-turn IN SITU de la FFT 2D en una sola memoria (URAM),
// con dos muestras por palabra. Modulo de prueba para la sintesis de la URAM
// (doc/diseno_fft2d.md, borrador, F2 a F4 y F6). Ciclo a ciclo igual al modelo
// cpp/corner_turn.hpp, que es la especificacion; teoria en
// model/corner_turn_theory.py.
//
// ENTRADA: la salida de la pasada 1 (filas de la bobina), una muestra {im, re}
// de 2*NB bits por ciclo con i_valid. Cada fila de N1 muestras llega contigua;
// entre filas puede haber huecos (como sale de fft1d_r22sdf). Indice de
// escritura t = fila * N1 + slot.
// SALIDA: la entrada de la pasada 2, una muestra por ciclo, T = N1 * N2 seguidas
// por bobina (sin huecos adentro: el nucleo de la pasada 2 los necesita
// contiguos); en la posicion s sale la muestra t = Q(s) de la misma bobina:
//
//   ADDR_MODE 0 (A, recomendado): s = c * N2 + k  ->  t = k * N1 + c
//   ADDR_MODE 1 (B):              s = x * N2 + k  ->  t = k * N1 + br(x)
//   ADDR_MODE 2 (B + fftshift):   s = x * N2 + k  ->  t = k * N1 + br(x ^ N1/2)
//
// IN SITU. La bobina j se escribe en W_j(t) y se lee en W_{j+1}(s) = W_j(Q(s)):
// la j + 1 se escribe donde se va leyendo la j. W_j = Q^j es una permutacion de
// los NB_ADDR = log2(T) bits de la direccion (mas un XOR en el modo 2):
// bit i de W_j(s) = s[SRC(j, i)] ^ XOR(j, i), con j = fase de la bobina mod
// PERIOD (19, 4 y 8 en 1024 x 512). Hardware: un contador de fase por puerto y,
// por bit de direccion, un mux de PERIOD entradas (las tablas son constantes de
// elaboracion: q_src, tab_src y tab_xor, abajo).
//
// MEMORIA. DEPTH = T / 2 palabras de 4*NB bits (2^18 x 64 con los defaults:
// exactamente las 64 URAM288 del XCK26, 64 x 4096 x 64 bits; UG573 v1.14 cap. 2,
// la URAM es 4K x 72). Direccion fisica: palabra = fis >> 1, mitad = fis & 1. Se
// escribe media palabra con byte write enable (8 columnas de NB/2 bits: 8 con
// NB = 16, 9 con NB = 18, que son los anchos de byte de la URAM en modo
// PARITY_INTERLEAVED, UG573 v1.14 cap. 2, "Byte Write Enable"); se lee la palabra
// entera y un mux elige la mitad. Lectura y escritura en el mismo ciclo; si es
// la misma direccion (solo con K0 = N1 - 1), la lectura da el dato viejo
// (read-first: el puerto A se ejecuta antes que el B; UG573 v1.14 cap. 2, "Dual
// port operation is achieved by executing port A operation followed by port B
// operation in a single cycle"; "Address collision is not possible with
// UltraRAM").
//
//   MEM_IMPL 0: memoria inferida con (* ram_style = "ultra" *), escrita igual que
//              la plantilla interna de xpm_memory.sv de Vivado 2024.2 (SDP,
//              read_first): un always por columna de escritura, la lectura
//              registrada con el enable y RD_LAT - 1 registros mas, cada uno con
//              el enable de lectura atrasado. Simula con el flujo del repo.
//   MEM_IMPL 1: xpm_memory_sdpram (MEMORY_PRIMITIVE "ultra", WRITE_MODE_B
//              "read_first", READ_LATENCY_B = RD_LAT). Plan B si la inferencia
//              no da URAM. Para simularlo, XSim necesita -L xpm (run_xsim.tcl
//              no lo pasa).
//
// LECTOR. La bobina j se empieza a leer cuando el escritor recibe la muestra K0
// de la ULTIMA fila (t = (N2 - 1) * N1 + K0); la fila que falta llega contigua.
// Margenes (corner_turn_theory.py): RAW >= N2 + K0 en el modo A; WAR = N1 - 1 - K0.
//
// PIPELINE: un registro de direccion por puerto; la lectura de la memoria y
// RD_LAT - 1 registros mas (Vivado puede meterlos en la URAM: OREG, REG_CAS);
// el mux de mitad y el registro de salida, con CE = valid y sin reset: o_data
// queda quieto entre salidas. LATENCY = RD_LAT + 2 de la muestra de disparo al
// primer o_valid de la bobina (convencion de la FFT).
//
// o_err (pulso, un ciclo despues de detectarlo): el lector esta en la bobina que
// todavia se escribe y la muestra que lee no se escribio antes de este ciclo
// (Q(s) >= contador del escritor; solo si la ultima fila llega con huecos), o
// llego un disparo con el lector ocupado.
//
// i_rst: sincronico, activo alto: contadores, fases, valids y o_err (UG573 v1.14
// cap. 2: los FF que manejan los pines de control de la URAM tienen que tener
// reset sincronico). Los datos y la memoria no se resetean.
//
// CASCADE_HEIGHT: atributo cascade_height de la memoria. 0 o 1 = SIN cascada:
// Vivado 2024.2 lo toma como pedido explicito (Synth 8-5759, "This RAM won't be
// implemented using URAM cascade chain") y arma las 64 URAM en paralelo con un
// mux 64:1 en la fabrica (2390 LUT y 9818 FF). 16 (default) arma 4 cadenas de 16
// URAM, una por region de reloj, y un mux 4:1; 64, una sola cadena. Implementado
// a 200 MHz (2026-12-06): 16 -> WNS +1,587 ns, 301 LUT, 393 FF; 64 -> +0,293 ns
// (RD_LAT = 8) y +1,426 ns (RD_LAT = 12). Con xpm_memory, 0 si deja decidir a Vivado.
// -----------------------------------------------------------------------------
module corner_turn #(
  parameter int N1             = 1024,    // muestras por fila (pasada 1)
  parameter int N2             = 512,     // filas por bobina (pasada 2)
  parameter int NB             = 16,      // bits por componente: muestra de 2*NB bits
  parameter int RD_LAT         = 8,       // etapas de lectura de la memoria (>= 1)
  parameter int K0             = 0,       // muestra de la ultima fila que dispara al lector
  parameter int ADDR_MODE      = 0,       // 0: A; 1: B; 2: B + fftshift en x
  parameter int MEM_IMPL       = 0,       // 0: inferida; 1: xpm_memory_sdpram
  parameter int CASCADE_HEIGHT = 16       // 16: 4 cadenas de 16 URAM; 0 o 1: sin cascada
)(
  input  wire               i_clock,
  input  wire               i_rst,        // sincronico, activo alto
  input  wire               i_valid,
  input  wire [2*NB-1:0]    i_data,       // {im, re}
  output wire               o_valid,
  output wire               o_last,       // ultima muestra de la bobina
  output wire               o_err,
  output wire [2*NB-1:0]    o_data        // {im, re}
);

  localparam int LOG2_N1   = $clog2(N1);
  localparam int LOG2_N2   = $clog2(N2);
  localparam int NB_ADDR   = LOG2_N1 + LOG2_N2;       // direccion fisica (palabra + mitad)
  localparam int NB_WADDR  = NB_ADDR - 1;             // direccion de palabra
  localparam int T         = N1 * N2;
  localparam int DEPTH     = T / 2;
  localparam int NB_SAMPLE = 2 * NB;
  localparam int NB_WORD   = 4 * NB;
  localparam int NB_COL    = NB / 2;                  // 8 columnas por palabra
  localparam int TRIG      = (N2 - 1) * N1 + K0;
  localparam int MAX_PER   = 64;

  // ------------------------------------------------------ Q y las tablas
  // bit i de Q(s) = s[q_src(i)] ^ q_xor(i) (cpp/corner_turn.hpp: q_src, q_xor).
  function automatic int q_src(input int i);
    if (ADDR_MODE == 0)
      return (i < LOG2_N1) ? i + LOG2_N2 : i - LOG2_N1;
    else
      return (i < LOG2_N1) ? LOG2_N2 + LOG2_N1 - 1 - i : i - LOG2_N1;
  endfunction

  function automatic int q_xor(input int i);
    return (ADDR_MODE == 2 && i == 0) ? 1 : 0;
  endfunction

  // W_0 = identidad, W_{j+1} = W_j o Q: SRC(j, i) = q_src aplicado j veces a i;
  // XOR(j, i) = XOR de q_xor(SRC(k, i)) para k < j.
  function automatic int tab_src(input int j, input int i);
    int s;
    s = i;
    for (int k = 0; k < j; k++) s = q_src(s);
    return s;
  endfunction

  function automatic int tab_xor(input int j, input int i);
    int s, x;
    s = i;
    x = 0;
    for (int k = 0; k < j; k++) begin
      x = x ^ q_xor(s);
      s = q_src(s);
    end
    return x;
  endfunction

  function automatic int calc_period();
    for (int j = 1; j < MAX_PER; j++) begin
      bit id;
      id = 1'b1;
      for (int i = 0; i < NB_ADDR; i++)
        if (tab_src(j, i) != i || tab_xor(j, i) != 0) id = 1'b0;
      if (id) return j;
    end
    return 0;
  endfunction

  // Margen RAW minimo con la ultima fila contigua (corner_turn_theory.py, parte 2):
  // para la posicion s que lee la ultima fila de la columna x,
  // s + 1 + K0 - slot(Q(s)) >= 1.
  function automatic longint raw_margin_min();
    longint m, s, t, slot, v;
    m = longint'(1) << 40;
    for (longint x = 0; x < N1; x++) begin
      s = x * N2 + (N2 - 1);
      t = 0;
      for (int i = 0; i < NB_ADDR; i++)
        t = t | ((((s >> q_src(i)) & 1) ^ q_xor(i)) << i);
      slot = t % N1;
      v = s + 1 + K0 - slot;
      if (v < m) m = v;
    end
    return m;
  endfunction

  localparam int     PERIOD = calc_period();
  localparam int     NB_PH  = (PERIOD > 1) ? $clog2(PERIOD) : 1;
  localparam longint RAW_M  = raw_margin_min();

  // --------------------------------------------------- chequeo de parametros
  // Los static_assert del modelo. Doble $fatal: el de elaboracion lo respetan
  // Vivado y XSim; iverilog lo ignora en silencio, asi que el del initial lo hace
  // cortar en tiempo 0.
  `ifndef __SYNTHESIS__
  generate
    if (N1 < 2 || N1 != (1 << LOG2_N1) || N2 < 2 || N2 != (1 << LOG2_N2)) begin : g_err_n
      $fatal(1, "corner_turn: N1=%0d y N2=%0d tienen que ser potencias de 2 >= 2", N1, N2);
      initial $fatal(1, "corner_turn: N1=%0d y N2=%0d tienen que ser potencias de 2 >= 2", N1, N2);
    end
    if (NB_ADDR > 30) begin : g_err_t
      $fatal(1, "corner_turn: N1 * N2 > 2^30");
      initial $fatal(1, "corner_turn: N1 * N2 > 2^30");
    end
    if (NB < 2 || NB > 18 || (NB % 2) != 0) begin : g_err_nb
      $fatal(1, "corner_turn: NB=%0d tiene que ser par y estar en [2, 18] (palabra de 4*NB <= 72 bits)", NB);
      initial $fatal(1, "corner_turn: NB=%0d tiene que ser par y estar en [2, 18] (palabra de 4*NB <= 72 bits)", NB);
    end
    if (RD_LAT < 1 || RD_LAT > 16) begin : g_err_rd_lat
      $fatal(1, "corner_turn: RD_LAT=%0d tiene que estar en [1, 16]", RD_LAT);
      initial $fatal(1, "corner_turn: RD_LAT=%0d tiene que estar en [1, 16]", RD_LAT);
    end
    if (K0 < 0 || K0 >= N1) begin : g_err_k0
      $fatal(1, "corner_turn: K0=%0d tiene que estar en [0, N1 - 1]", K0);
      initial $fatal(1, "corner_turn: K0=%0d tiene que estar en [0, N1 - 1]", K0);
    end
    if (ADDR_MODE < 0 || ADDR_MODE > 2) begin : g_err_mode
      $fatal(1, "corner_turn: ADDR_MODE=%0d tiene que ser 0, 1 o 2", ADDR_MODE);
      initial $fatal(1, "corner_turn: ADDR_MODE=%0d tiene que ser 0, 1 o 2", ADDR_MODE);
    end
    if (MEM_IMPL < 0 || MEM_IMPL > 1) begin : g_err_impl
      $fatal(1, "corner_turn: MEM_IMPL=%0d tiene que ser 0 o 1", MEM_IMPL);
      initial $fatal(1, "corner_turn: MEM_IMPL=%0d tiene que ser 0 o 1", MEM_IMPL);
    end
    if (MEM_IMPL == 1 && NB_COL != 8 && NB_COL != 9) begin : g_err_xpm_nb
      $fatal(1, "corner_turn: con MEM_IMPL = 1 (XPM) NB tiene que ser 16 o 18 (byte de 8 o 9 bits), no %0d", NB);
      initial $fatal(1, "corner_turn: con MEM_IMPL = 1 (XPM) NB tiene que ser 16 o 18 (byte de 8 o 9 bits), no %0d", NB);
    end
    if (CASCADE_HEIGHT < 0 || CASCADE_HEIGHT > 64) begin : g_err_casc
      $fatal(1, "corner_turn: CASCADE_HEIGHT=%0d tiene que estar en [0, 64]", CASCADE_HEIGHT);
      initial $fatal(1, "corner_turn: CASCADE_HEIGHT=%0d tiene que estar en [0, 64]", CASCADE_HEIGHT);
    end
    if (PERIOD < 1) begin : g_err_period
      $fatal(1, "corner_turn: el generador no tiene periodo < %0d", MAX_PER);
      initial $fatal(1, "corner_turn: el generador no tiene periodo < %0d", MAX_PER);
    end
    if (RAW_M < 1) begin : g_err_raw
      $fatal(1, "corner_turn: con ADDR_MODE=%0d, N1=%0d y N2=%0d el lector alcanza al escritor en la ultima fila (margen %0d): subir K0 (la opcion B necesita K0 > 0 si N1 >= 4 N2)", ADDR_MODE, N1, N2, RAW_M);
      initial $fatal(1, "corner_turn: con ADDR_MODE=%0d, N1=%0d y N2=%0d el lector alcanza al escritor en la ultima fila (margen %0d): subir K0 (la opcion B necesita K0 > 0 si N1 >= 4 N2)", ADDR_MODE, N1, N2, RAW_M);
    end
  endgenerate
  `endif // __SYNTHESIS__

  // =========================================================================
  // Escritor y lector (contadores, fases)
  // =========================================================================
  reg  [NB_ADDR-1:0] r_w_cnt = '0;     // muestra t de la bobina que se escribe
  reg  [NB_PH-1:0]   r_w_ph  = '0;     // fase de esa bobina (mod PERIOD)
  reg                r_same  = 1'b0;   // el lector esta en la bobina que todavia se escribe
  reg                r_r_act = 1'b0;
  reg  [NB_ADDR-1:0] r_r_cnt = '0;     // posicion s
  reg  [NB_PH-1:0]   r_r_ph  = '0;

  wire w_wrap      = i_valid && (r_w_cnt == NB_ADDR'(T - 1));
  wire w_trig      = i_valid && (r_w_cnt == NB_ADDR'(TRIG));
  wire w_r_lastpos = r_r_act && (r_r_cnt == NB_ADDR'(T - 1));
  wire w_busy      = r_r_act && !w_r_lastpos;

  wire [NB_PH-1:0] w_w_ph_next = (r_w_ph == NB_PH'(PERIOD - 1)) ? '0 : r_w_ph + 1'b1;

  // --------------------------------------------------- generador de direcciones
  wire [NB_ADDR-1:0] w_waddr;          // W_{fase del escritor}(t)
  wire [NB_ADDR-1:0] w_raddr;          // W_{fase del lector}(s)
  wire [NB_ADDR-1:0] w_qr;             // Q(s): la muestra que lee el lector

  genvar gi, gj;
  generate
    for (gi = 0; gi < NB_ADDR; gi = gi + 1) begin : g_addr
      wire [PERIOD-1:0] w_cand_w;
      wire [PERIOD-1:0] w_cand_r;
      for (gj = 0; gj < PERIOD; gj = gj + 1) begin : g_ph
        localparam int SRC = tab_src(gj, gi);
        localparam bit XB  = tab_xor(gj, gi) != 0;
        assign w_cand_w[gj] = r_w_cnt[SRC] ^ XB;
        assign w_cand_r[gj] = r_r_cnt[SRC] ^ XB;
      end
      assign w_waddr[gi] = w_cand_w[r_w_ph];
      assign w_raddr[gi] = w_cand_r[r_r_ph];
      localparam int QS = q_src(gi);
      localparam bit QX = q_xor(gi) != 0;
      assign w_qr[gi] = r_r_cnt[QS] ^ QX;
    end
  endgenerate

  wire w_raw_err = r_r_act && r_same && (w_qr >= r_w_cnt);

  // ---------------------------------------------------------- control
  reg r_err = 1'b0;

  always @(posedge i_clock) begin
    if (i_rst) begin
      r_w_cnt <= '0;
      r_w_ph  <= '0;
      r_same  <= 1'b0;
      r_r_act <= 1'b0;
      r_r_cnt <= '0;
      r_r_ph  <= '0;
      r_err   <= 1'b0;
    end
    else begin
      if (i_valid)
        r_w_cnt <= w_wrap ? '0 : r_w_cnt + 1'b1;
      if (w_wrap)
        r_w_ph <= w_w_ph_next;
      if (w_trig) begin
        r_r_act <= 1'b1;
        r_r_cnt <= '0;
        r_r_ph  <= w_w_ph_next;        // el lector de la bobina j usa la fase j + 1
      end
      else if (r_r_act) begin
        r_r_act <= !w_r_lastpos;
        r_r_cnt <= w_r_lastpos ? '0 : r_r_cnt + 1'b1;
      end
      r_same <= (w_trig || r_same) && !w_wrap;
      r_err  <= w_raw_err || (w_trig && w_busy);
    end
  end

  // =========================================================================
  // Registros de direccion de los dos puertos (mismo retardo hasta la memoria)
  // =========================================================================
  reg  [NB_WADDR-1:0]  r_wa    = '0;
  reg                  r_wh    = 1'b0;
  reg  [NB_SAMPLE-1:0] r_wd    = '0;
  reg                  r_we    = 1'b0;
  reg  [NB_WADDR-1:0]  r_ra    = '0;
  reg                  r_rh    = 1'b0;
  reg                  r_rlast = 1'b0;
  reg                  r_rv    = 1'b0;

  always @(posedge i_clock) begin
    if (i_valid) begin
      r_wa <= w_waddr[NB_ADDR-1:1];
      r_wh <= w_waddr[0];
      r_wd <= i_data;
    end
    if (r_r_act) begin
      r_ra    <= w_raddr[NB_ADDR-1:1];
      r_rh    <= w_raddr[0];
      r_rlast <= w_r_lastpos;
    end
  end

  always @(posedge i_clock) begin
    if (i_rst) begin
      r_we <= 1'b0;
      r_rv <= 1'b0;
    end
    else begin
      r_we <= i_valid;
      r_rv <= r_r_act;
    end
  end

  // Escritura: la muestra en las dos mitades, y el byte write enable elige una.
  wire [NB_WORD-1:0] w_wword = {r_wd, r_wd};
  wire [7:0]         w_bwe   = !r_we ? 8'h00 : (r_wh ? 8'hF0 : 8'h0F);

  // =========================================================================
  // Memoria: DEPTH x NB_WORD, lectura de RD_LAT ciclos (salida w_rdata)
  // =========================================================================
  wire [NB_WORD-1:0] w_rdata;

  generate
    if (MEM_IMPL == 0) begin : g_mem_infer
      (* ram_style = "ultra", cascade_height = CASCADE_HEIGHT *)
      reg [NB_WORD-1:0] mem [0:DEPTH-1];

      // un always por columna, como xpm_memory (gen_byte_narrow)
      for (genvar col = 0; col < 8; col = col + 1) begin : g_col
        always @(posedge i_clock) begin
          if (w_bwe[col])
            mem[r_wa][col*NB_COL +: NB_COL] <= w_wword[col*NB_COL +: NB_COL];
        end
      end

      // lectura: primera etapa con el enable de lectura; las demas, con el
      // enable atrasado (sin reset), como xpm_memory (gen_doutb_pipe)
      reg [NB_WORD-1:0] r_rd [0:RD_LAT-1];
      reg               r_en [0:RD_LAT-1];

      initial begin
        for (int k = 0; k < RD_LAT; k++) begin
          r_rd[k] = '0;
          r_en[k] = 1'b0;
        end
      end

      always @(posedge i_clock) begin
        r_en[0] <= r_rv;
        if (r_rv)
          r_rd[0] <= mem[r_ra];
      end

      for (genvar k = 1; k < RD_LAT; k = k + 1) begin : g_rd
        always @(posedge i_clock) begin
          r_en[k] <= r_en[k-1];
          if (r_en[k-1])
            r_rd[k] <= r_rd[k-1];
        end
      end

      assign w_rdata = r_rd[RD_LAT-1];
    end
    else begin : g_mem_xpm
      xpm_memory_sdpram #(
        .ADDR_WIDTH_A            (NB_WADDR),
        .ADDR_WIDTH_B            (NB_WADDR),
        .AUTO_SLEEP_TIME         (0),
        .BYTE_WRITE_WIDTH_A      (NB_COL),
        .CASCADE_HEIGHT          (CASCADE_HEIGHT),
        .CLOCKING_MODE           ("common_clock"),
        .ECC_MODE                ("no_ecc"),
        .MEMORY_INIT_FILE        ("none"),
        .MEMORY_INIT_PARAM       ("0"),
        .MEMORY_OPTIMIZATION     ("true"),
        .MEMORY_PRIMITIVE        ("ultra"),
        .MEMORY_SIZE             (DEPTH * NB_WORD),
        .MESSAGE_CONTROL         (0),
        .READ_DATA_WIDTH_B       (NB_WORD),
        .READ_LATENCY_B          (RD_LAT),
        .READ_RESET_VALUE_B      ("0"),
        .RST_MODE_A              ("SYNC"),
        .RST_MODE_B              ("SYNC"),
        .SIM_ASSERT_CHK          (0),
        .USE_EMBEDDED_CONSTRAINT (0),
        .USE_MEM_INIT            (0),
        .WAKEUP_TIME             ("disable_sleep"),
        .WRITE_DATA_WIDTH_A      (NB_WORD),
        .WRITE_MODE_B            ("read_first")
      ) u_mem (
        .clka           (i_clock),
        .ena            (1'b1),
        .wea            (w_bwe),
        .addra          (r_wa),
        .dina           (w_wword),
        .injectsbiterra (1'b0),
        .injectdbiterra (1'b0),
        .clkb           (i_clock),
        .rstb           (1'b0),
        .enb            (r_rv),
        .regceb         (1'b1),
        .addrb          (r_ra),
        .doutb          (w_rdata),
        .sbiterrb       (),
        .dbiterrb       (),
        .sleep          (1'b0)
      );
    end
  endgenerate

  // =========================================================================
  // Banda lateral (mitad, ultima, valid) al paso de la memoria, y salida
  // =========================================================================
  reg r_v  [0:RD_LAT-1];      // valid (con reset)
  reg r_se [0:RD_LAT-1];      // enable de la banda lateral (sin reset), = r_en
  reg r_h  [0:RD_LAT-1];
  reg r_l  [0:RD_LAT-1];

  initial begin
    for (int k = 0; k < RD_LAT; k++) begin
      r_v[k]  = 1'b0;
      r_se[k] = 1'b0;
      r_h[k]  = 1'b0;
      r_l[k]  = 1'b0;
    end
  end

  always @(posedge i_clock) begin
    r_v[0]  <= i_rst ? 1'b0 : r_rv;
    r_se[0] <= r_rv;
    if (r_rv) begin
      r_h[0] <= r_rh;
      r_l[0] <= r_rlast;
    end
  end

  generate
    for (gi = 1; gi < RD_LAT; gi = gi + 1) begin : g_side
      always @(posedge i_clock) begin
        r_v[gi]  <= i_rst ? 1'b0 : r_v[gi-1];
        r_se[gi] <= r_se[gi-1];
        if (r_se[gi-1]) begin
          r_h[gi] <= r_h[gi-1];
          r_l[gi] <= r_l[gi-1];
        end
      end
    end
  endgenerate

  reg                 r_o_valid = 1'b0;
  reg                 r_o_last  = 1'b0;
  reg [NB_SAMPLE-1:0] r_o_data  = '0;

  wire w_vl = r_v[RD_LAT-1];

  always @(posedge i_clock) begin
    if (i_rst) begin
      r_o_valid <= 1'b0;
      r_o_last  <= 1'b0;
    end
    else begin
      r_o_valid <= w_vl;
      r_o_last  <= w_vl && r_l[RD_LAT-1];
    end
    if (w_vl && !i_rst)
      r_o_data <= r_h[RD_LAT-1] ? w_rdata[NB_SAMPLE +: NB_SAMPLE] : w_rdata[0 +: NB_SAMPLE];
  end

  assign o_valid = r_o_valid;
  assign o_last  = r_o_last;
  assign o_err   = r_err;
  assign o_data  = r_o_data;

endmodule
`endif
`default_nettype wire
