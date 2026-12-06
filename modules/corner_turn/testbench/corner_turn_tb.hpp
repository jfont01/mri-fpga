#pragma once

#include "../cpp/corner_turn.hpp"

#include <filesystem>

namespace corner_turn_tb {

struct tb_args {
    std::filesystem::path case_dir {"."};
    int n_cycles {0};        // 0: automatico (el estimulo entero, con la cola)
};

tb_args parse_args(int argc, char** argv);
void run_tb(const tb_args& args);

} // namespace corner_turn_tb
