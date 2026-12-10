/*******************************************************************************
 * Copyright (C) 2025-2026 Theodore Chang
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with this program.  If not, see <http://www.gnu.org/licenses/>.
 ******************************************************************************/

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <ezp/mumps.parser.hpp>
#include <limits>
#include <random>
#include <thread>

using namespace ezp;
using namespace std::chrono;

#ifdef EZP_ENABLE_TEST
#include <catch2/catchy.hpp>
#else
#define REQUIRE(...) \
    do { (void)(__VA_ARGS__); } while(false)
#endif

static auto REPEAT = 10;

template<data_t DT> auto random_mumps() {
    const auto& comm_world{mpl::environment::comm_world()};

    blacs_env<>::do_not_manage_mpi();

    auto solver = mumps<DT, int>();
    mumps_set("--printing-level 0", solver);

    for(auto K = 0; K < REPEAT; ++K) {
        auto seed = static_cast<int>(duration_cast<nanoseconds>(system_clock::now().time_since_epoch()).count());
        comm_world.allreduce(mpl::max<int>(), seed);
        std::mt19937 gen(seed);

        const auto NRHS = std::uniform_int_distribution(1, 10)(gen);
        const auto N = std::uniform_int_distribution(1, 100)(gen);

        if(0 == comm_world.rank()) printf("Seed: %d, N: %d, NRHS: %d\n", seed, N, NRHS);

        std::vector<int> ia, ja;
        std::vector<DT> a, b;

        if(0 == comm_world.rank()) {
            ia.resize(N);
            ja.resize(N);
            a.resize(N);
            b.resize(N * NRHS);

            for(auto i = 0; i < N; i++) {
                ia[i] = ja[i] = i + 1;
                a[i] = i + 1;
            }

            std::fill(b.begin(), b.end(), DT{1});
        }

        [[maybe_unused]] auto info = solver.solve({N, N, ia.data(), ja.data(), a.data()}, {N, NRHS, b.data()});

        if(0 == comm_world.rank()) REQUIRE(info == 0);

        info = solver.solve({N, NRHS, b.data()});

        if(0 == comm_world.rank()) REQUIRE(info == 0);
    }

    solver.icntl_output_error_message(0);
    solver.icntl_output_diagnostic_statistics_warning(0);
    solver.icntl_output_global_information(0);
    solver.icntl_printing_level(0);
    solver.icntl_permutation_and_scaling(0);
    solver.icntl_symmetric_permutation(0);
    solver.icntl_scaling_strategy(0);
    solver.icntl_transpose_matrix(0);
    solver.icntl_iterative_refinement(0);
    solver.icntl_error_analysis(0);
    solver.icntl_ordering_strategy(0);
    solver.icntl_root_parallelism(0);
    solver.icntl_working_space_percentage_increase(0);
    solver.icntl_compression_block_format(0);
    solver.icntl_openmp_threads(0);
    solver.icntl_distribution_strategy_input(0);
    solver.icntl_schur_complement(0);
    solver.icntl_distribution_strategy_solution(0);
    solver.icntl_out_of_core(0);
    solver.icntl_maximum_working_memory(0);
    solver.icntl_null_pivot_row_detection(0);
    solver.icntl_deficient_and_null_space_basis(0);
    solver.icntl_schur_complement_solution(0);
    solver.icntl_rhs_block_size(0);
    solver.icntl_ordering_computation(0);
    solver.icntl_inverse_computation(0);
    solver.icntl_forward_elimination(0);
    solver.icntl_determinant_computation(0);
    solver.icntl_out_of_core_file(0);
    solver.icntl_blr(0);
    solver.icntl_blr_variant(0);
    solver.icntl_blr_compression(0);
    solver.icntl_lu_compression_rate(0);
    solver.icntl_block_compression_rate(0);
    solver.icntl_tree_parallelism(0);
    solver.icntl_compact_working_space(0);
    solver.icntl_rank_revealing_factorization(0);
    solver.icntl_symbolic_factorization(0);

    mumps_set("--output-error-message 0 "
              "--output-diagnostic-statistics-warning 0 "
              "--output-global-information 0 "
              "--printing-level 0 "
              "--permutation-and-scaling 0 "
              "--symmetric-permutation 0 "
              "--scaling-strategy 0 "
              "--transpose-matrix 0 "
              "--iterative-refinement 0 "
              "--error-analysis 0 "
              "--ordering-strategy 0 "
              "--root-parallelism 0 "
              "--working-space-percentage-increase 0 "
              "--compression-block-format 0 "
              "--openmp-threads 0 "
              "--distribution-strategy-input 0 "
              "--schur-complement 0 "
              "--distribution-strategy-solution 0 "
              "--out-of-core 0 "
              "--maximum-working-memory 0 "
              "--null-pivot-row-detection 0 "
              "--deficient-and-null-space-basis 0 "
              "--schur-complement-solution 0 "
              "--rhs-block-size 0 "
              "--ordering-computation 0 "
              "--inverse-computation 0 "
              "--forward-elimination 0 "
              "--determinant-computation 0 "
              "--out-of-core-file 0 "
              "--blr 0 "
              "--blr-variant 0 "
              "--blr-compression 0 "
              "--lu-compression-rate 0 "
              "--block-compression-rate 0 "
              "--tree-parallelism 0 "
              "--compact-working-space 0 "
              "--rank-revealing-factorization 0 "
              "--symbolic-factorization 0 ",
              solver);
}

template<data_t DT> auto distributed_mumps() {
    const auto& comm_world{mpl::environment::comm_world()};

    blacs_env<>::do_not_manage_mpi();

    constexpr int N = 12, NRHS = 2;

    const auto size = static_cast<int>(comm_world.size());
    const auto rank = static_cast<int>(comm_world.rank());

    if(size > N) return;

    const auto block = N / size;
    const auto remainder = N % size;

    const auto local_n = block + (rank < remainder ? 1 : 0);
    const auto begin = rank * block + std::min(rank, remainder);

    std::vector<int> irn, jcn;
    std::vector<DT> a;

    const auto add = [&](const int row, const int col, const DT value) {
        irn.push_back(row + 1);
        jcn.push_back(col + 1);
        a.push_back(value);
    };

    for(auto i = 0; i < local_n; ++i) {
        const auto row = begin + i;

        if(row > 0) add(row, row - 1, DT{-1});
        add(row, row, DT{4});
        if(row + 1 < N) add(row, row + 1, DT{-1});
    }

    const auto rhs = [](const int row) {
        auto value = 4.;
        if(row > 0) value -= 1.;
        if(row + 1 < N) value -= 1.;
        return static_cast<DT>(value);
    };

    std::vector<DT> b;
    if(0 == rank) {
        b.resize(N * NRHS);
        for(auto K = 0; K < NRHS; ++K)
            for(auto I = 0; I < N; ++I) b[I + K * N] = rhs(I);
    }

    auto solver = mumps<DT, int, distribution_category::distributed_matrix>();
    mumps_set("--printing-level 0", solver);

    [[maybe_unused]] const auto tolerance = 1000 * std::numeric_limits<work_t<DT>>::epsilon();

    [[maybe_unused]] auto info = solver.solve({N, static_cast<int>(irn.size()), irn.data(), jcn.data(), a.data()}, {N, NRHS, b.data()});

    if(0 == rank) {
        REQUIRE(info == 0);
        for([[maybe_unused]] const auto value : b) REQUIRE(std::abs(value - DT{1}) < tolerance);

        for(auto K = 0; K < NRHS; ++K)
            for(auto I = 0; I < N; ++I) b[I + K * N] = rhs(I);
    }

    info = solver.solve({N, NRHS, b.data()});

    if(0 == rank) {
        REQUIRE(info == 0);
        for([[maybe_unused]] const auto value : b) REQUIRE(std::abs(value - DT{1}) < tolerance);
    }
}

#ifdef EZP_ENABLE_TEST
TEST_CASE("Distributed DMUMPS", "[Sparse Solver]") {
#else
void distributed_dmumps() {
#endif
    distributed_mumps<double>();
}

#ifdef EZP_ENABLE_TEST
TEST_CASE("Distributed SMUMPS", "[Sparse Solver]") {
#else
void distributed_smumps() {
#endif
    distributed_mumps<float>();
}

#ifdef EZP_ENABLE_TEST
TEST_CASE("Distributed ZMUMPS", "[Sparse Solver]") {
#else
void distributed_zmumps() {
#endif
    distributed_mumps<complex16>();
}

#ifdef EZP_ENABLE_TEST
TEST_CASE("Distributed CMUMPS", "[Sparse Solver]") {
#else
void distributed_cmumps() {
#endif
    distributed_mumps<complex8>();
}

#ifdef EZP_ENABLE_TEST
TEST_CASE("Random DMUMPS", "[Sparse Solver]") {
#else
void random_dmumps() {
#endif
    random_mumps<double>();
}

#ifdef EZP_ENABLE_TEST
TEST_CASE("Random SMUMPS", "[Sparse Solver]") {
#else
void random_smumps() {
#endif
    random_mumps<float>();
}

#ifdef EZP_ENABLE_TEST
TEST_CASE("Random ZMUMPS", "[Sparse Solver]") {
#else
void random_zmumps() {
#endif
    random_mumps<complex16>();
}

#ifdef EZP_ENABLE_TEST
TEST_CASE("Random CMUMPS", "[Sparse Solver]") {
#else
void random_cmumps() {
#endif
    random_mumps<complex8>();
}

#ifndef EZP_ENABLE_TEST
int main(const int argc, const char* argv[]) {
    if(argc <= 1) {
        volatile int i = 0;
        while(0 == i) std::this_thread::sleep_for(seconds(10));
    }
    else REPEAT = static_cast<int>(std::strtol(argv[1], nullptr, 10));

    distributed_dmumps();
    distributed_smumps();
    distributed_zmumps();
    distributed_cmumps();

    random_dmumps();
    random_smumps();
    random_zmumps();
    random_cmumps();

    return 0;
}
#endif
