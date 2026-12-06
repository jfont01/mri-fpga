// corner_turn_tb.cpp
//
// Generador de vectores de corner_turn (etapa sim; NO es el gtest).
//
// Corre el modelo ciclo a ciclo (corner_turn_model) con el estimulo del caso
// (corner_turn_stimulus.hpp) y vuelca con VectorTraceFiles:
//
//   simulation/vectors/stimuli/in_ports/{i_rst,i_valid,i_data}.dat
//   simulation/vectors/expected/out_ports/{o_valid,o_last,o_err,o_data}.dat
//
// N_CYCLES = 0 (default del JSON): automatico, el estimulo entero (con la cola
// para que el lector de la ultima bobina termine). Con N_CYCLES mayor, la cola
// sigue sin entradas; con N_CYCLES menor, se corta (solo avisa).
//
// Semantica de muestreo (igual que los otros tb): por cada ciclo se fija la
// entrada, se avanza sim.cycle() y se muestrea. La linea c tiene la entrada
// aplicada en el ciclo c y la salida DESPUES del flanco c.
//
// Con N_CYCLES automatico el tb se chequea solo (si no, sim falla): cada salida
// en su ciclo y con el dato de la definicion, o_err exactamente en las lecturas
// viejas. La verificacion completa es el gtest.

#include "corner_turn_tb.hpp"
#include "corner_turn_stimulus.hpp"

#include "rtlsim.hpp"

#include <cstddef>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace corner_turn_tb {

using corner_turn::word_t;
namespace stim = corner_turn_stimulus;

tb_args parse_args(int argc, char** argv)
{
    tb_args args;

    for (int i = 1; i < argc; ++i) {
        const std::string key = argv[i];

        if (key == "--case-dir") {
            if (++i >= argc) {
                throw std::runtime_error("missing value for --case-dir");
            }
            args.case_dir = argv[i];
        }
        else if (key == "--n-cycles" || key == "--N_CYCLES") {
            if (++i >= argc) {
                throw std::runtime_error("missing value for " + key);
            }
            args.n_cycles = std::stoi(argv[i]);
        }
        else {
            throw std::runtime_error("unknown argument: " + key);
        }
    }

    if (args.n_cycles < 0) {
        throw std::runtime_error("n_cycles must be non-negative");
    }

    return args;
}

void run_tb(const tb_args& args)
{
    using namespace corner_turn;

    const fs::path reports_dir = args.case_dir / "reports";
    fs::create_directories(reports_dir);

    std::ofstream report_file(reports_dir / "vm_summary.rpt");
    if (!report_file) {
        throw std::runtime_error("could not open report file");
    }

    const stim::Schedule sch = stim::build();
    const std::vector<stim::Expected::Out> exp = stim::expected_all(sch);
    const std::size_t n_auto   = sch.cycles.size();
    const std::size_t n_cycles = args.n_cycles > 0 ? static_cast<std::size_t>(args.n_cycles) : n_auto;

    rtl::ClockDomain               clk;
    corner_turn::corner_turn_model dut;
    rtl::Simulator                 sim(clk);

    sim.add(dut);
    sim.init();

    rtl::VectorTraceFiles vectors(args.case_dir);

    vectors.add_in_port("i_rst",   dut.i_rst);
    vectors.add_in_port("i_valid", dut.i_valid);
    vectors.add_in_port("i_data",  dut.i_data);

    vectors.add_out_port("o_valid", dut.o_valid);
    vectors.add_out_port("o_last",  dut.o_last);
    vectors.add_out_port("o_err",   dut.o_err);
    vectors.add_out_port("o_data",  dut.o_data);

    std::cout << "[corner_turn_tb] N1 = " << N1 << ", N2 = " << N2 << ", NB = " << NB << ", RD_LAT = " << RD_LAT
              << ", K0 = " << K0 << ", ADDR_MODE = " << ADDR_MODE << ", PERIOD = " << PERIOD
              << ", N_COILS = " << stim::N_COILS << ", n_cycles = " << n_cycles
              << (args.n_cycles > 0 ? "" : " (automatico)") << "\n";

    std::vector<bool> exp_err(n_cycles, false);
    for (const auto& e : exp) {
        if (e.stale && std::size_t(e.err_cycle) < n_cycles) exp_err[e.err_cycle] = true;
    }

    std::size_t k = 0, n_valid = 0, n_late = 0, n_bad = 0, n_err = 0, n_err_bad = 0;
    long first_valid = -1, last_valid = -1;
    std::string first_msg;

    for (std::size_t c = 0; c < n_cycles; ++c) {
        const stim::Cycle in = c < n_auto ? sch.cycles[c] : stim::Cycle{};
        dut.i_rst   = bit_t(in.rst);
        dut.i_valid = bit_t(in.valid);
        dut.i_data  = in.data;

        sim.cycle();
        vectors.sample(sim);

        const bool ov = dut.o_valid.value().to_bool();
        const bool oe = dut.o_err.value().to_bool();
        n_err += oe ? 1 : 0;
        if (oe != exp_err[c]) {
            if (n_err_bad++ == 0 && first_msg.empty()) {
                first_msg = "o_err = " + std::to_string(oe) + " en el ciclo " + std::to_string(c);
            }
        }
        if (ov) {
            ++n_valid;
            if (first_valid < 0) first_valid = long(c);
            last_valid = long(c);
            if (k < exp.size()) {
                const auto& e = exp[k];
                if (long(c) != e.cycle && n_late++ == 0 && first_msg.empty()) {
                    first_msg = "salida " + std::to_string(k) + " en el ciclo " + std::to_string(c) +
                                ", esperada en el " + std::to_string(e.cycle);
                }
                if (!e.stale && (dut.o_data.value() != e.data || dut.o_last.value().to_bool() != e.last) &&
                    n_bad++ == 0 && first_msg.empty()) {
                    first_msg = "salida " + std::to_string(k) + ": o_data = " + std::to_string(dut.o_data.value()) +
                                ", esperado " + std::to_string(e.data);
                }
            }
            ++k;
        }
    }

    const bool ok = n_valid == exp.size() && n_late == 0 && n_bad == 0 && n_err_bad == 0;
    if (!ok) {
        const std::string msg = std::to_string(n_valid) + " de " + std::to_string(exp.size()) + " salidas, " +
                                std::to_string(n_late) + " fuera de tiempo, " + std::to_string(n_bad) +
                                " distintas de la definicion, " + std::to_string(n_err_bad) +
                                " ciclos con o_err mal" + (first_msg.empty() ? "" : " (primera: " + first_msg + ")");
        if (args.n_cycles == 0) {
            throw std::runtime_error(msg);
        }
        std::cerr << "[corner_turn_tb] AVISO: " << msg << "\n";
    }

    report_file << "VM SUMMARY\n";
    report_file << "==========\n\n";
    report_file << "module      : corner_turn\n";
    report_file << "case_dir    : " << args.case_dir << "\n";
    report_file << "n_cycles    : " << n_cycles << (args.n_cycles > 0 ? "" : " (automatico)") << "\n";
    report_file << "cycles      : " << sim.cycle_count() << "\n";
    report_file << "\n";

    report_file << "parameters\n";
    report_file << "----------\n";
    report_file << "N1          : " << N1 << "\n";
    report_file << "N2          : " << N2 << "\n";
    report_file << "NB          : " << NB << "\n";
    report_file << "RD_LAT      : " << RD_LAT << "\n";
    report_file << "K0          : " << K0 << "\n";
    report_file << "ADDR_MODE   : " << ADDR_MODE << "\n";
    report_file << "PERIOD      : " << PERIOD << "\n";
    report_file << "LATENCY     : " << LATENCY << " (RD_LAT + 2, del disparo al primer o_valid)\n";
    report_file << "N_COILS     : " << stim::N_COILS << "\n";
    report_file << "GAP_PCT     : " << stim::GAP_PCT << " (GAP_MAX " << stim::GAP_MAX << ")\n";
    report_file << "SEED        : " << stim::SEED << "\n";
    report_file << "RST_AT      : " << stim::RST_AT << "\n";
    report_file << "BAD         : coil " << stim::BAD_COIL << ", slot " << stim::BAD_SLOT << ", len "
                << stim::BAD_LEN << "\n";
    report_file << "\n";

    report_file << "results\n";
    report_file << "-------\n";
    report_file << "first_valid : " << first_valid << "\n";
    report_file << "last_valid  : " << last_valid << "\n";
    report_file << "n_valid     : " << n_valid << " (esperadas " << exp.size() << ")\n";
    report_file << "late        : " << n_late << "\n";
    report_file << "data != def : " << n_bad << "\n";
    report_file << "o_err       : " << n_err << " ciclos (" << n_err_bad << " distintos de lo esperado)\n";
    report_file << "status      : " << (ok ? "OK" : "INCOMPLETO") << "\n";
    report_file << "\n";

    report_file << "input_csv   : " << vectors.in_ports_csv()  << "\n";
    report_file << "output_csv  : " << vectors.out_ports_csv() << "\n";
    report_file << "input_dat   : " << vectors.in_dat_dir()    << "\n";
    report_file << "output_dat  : " << vectors.out_dat_dir()   << "\n";
}

} // namespace corner_turn_tb

int main(int argc, char** argv)
{
    try {
        const auto args = corner_turn_tb::parse_args(argc, argv);
        corner_turn_tb::run_tb(args);
        return 0;
    }
    catch (const std::exception& e) {
        std::cerr << "[corner_turn_tb] ERROR: " << e.what() << "\n";
        return 1;
    }
}
