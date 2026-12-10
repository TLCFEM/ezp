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

#include <chrono>
#include <cstdlib>
#include <ezp/pardiso.parser.hpp>
#include <random>
#include <thread>

#ifdef EZP_MKL

using namespace ezp;
using namespace std::chrono;

#ifdef EZP_ENABLE_TEST
#include <catch2/catchy.hpp>
#else
#define REQUIRE(...) \
    do { (void)(__VA_ARGS__); } while(false)
#endif

static auto REPEAT = 10;

template<data_t DT> auto random_pardiso() {
    const auto& comm_world{mpl::environment::comm_world()};

    blacs_env<>::do_not_manage_mpi();

    using solver_t = pardiso<DT, int_t>;

    for(auto K = 0; K < REPEAT; ++K) {
        auto seed = static_cast<int_t>(duration_cast<nanoseconds>(system_clock::now().time_since_epoch()).count());
        comm_world.allreduce(mpl::max<int_t>(), seed);
        std::mt19937 gen(seed);

        const auto NRHS = std::uniform_int_distribution(1, 10)(gen);
        const auto N = std::uniform_int_distribution(2, 100)(gen);

        if(0 == comm_world.rank()) printf("Seed: %d, N: %d, NRHS: %d\n", seed, N, NRHS);

        std::vector<int_t> ia, ja;
        std::vector<DT> a, b;

        if(0 == comm_world.rank()) {
            ia.resize(N + 1);
            ja.resize(N);
            a.resize(N);
            b.resize(N * NRHS);

            for(auto i = 0; i < N; i++) {
                ia[i] = ja[i] = i + 1;
                a[i] = i + 1;
            }
            ia[N] = N + 1;

            std::fill(b.begin(), b.end(), DT{1});
        }

        int_t mtype;
        if constexpr(std::is_same_v<DT, double>) mtype = 11;
        else if constexpr(std::is_same_v<DT, float>) mtype = 11;
        else if constexpr(std::is_same_v<DT, complex16>) mtype = 13;
        else if constexpr(std::is_same_v<DT, complex8>) mtype = 13;

        auto solver = solver_t(mtype);

        solver(0) = 1;  // solver default parameters overridden with provided by iparm
        solver(1) = 3;  // use METIS for fill-in reordering
        solver(7) = 2;  // max number of iterative refinement steps
        solver(9) = 13; // perturb the pivot elements with 1E-13
        solver(10) = 1; // use nonsymmetric permutation and scaling MPS
        solver(12) = 1; // switch on Maximum Weighted Matching algorithm (default for non-symmetric)

        [[maybe_unused]] auto info = solver.solve({N, N, ia.data(), ja.data(), a.data()}, {N, NRHS, b.data()});

        if(0 == comm_world.rank()) REQUIRE(info == 0);

        info = solver.solve({N, NRHS, b.data()});

        if(0 == comm_world.rank()) REQUIRE(info == 0);

        solver.iparm_default_value(0);
        solver.iparm_reducing_ordering(0);
        solver.iparm_user_permutation(0);
        solver.iparm_iterative_refinement(0);
        solver.iparm_pivoting_perturbation(0);
        solver.iparm_scaling(0);
        solver.iparm_transpose_matrix(0);
        solver.iparm_weighted_matching(0);
        solver.iparm_nnz_factor(0);
        solver.iparm_pivoting_type(0);
        solver.iparm_matrix_checker(0);
        solver.iparm_precision(0);
        solver.iparm_partial_solve(0);
        solver.iparm_zero_based_indexing(0);
        solver.iparm_schur_complement(0);
        solver.iparm_out_of_core(0);

        pardiso_set("--default-value 0 "
                    "--reducing-ordering 2 "
                    "--user-permutation 0 "
                    "--iterative-refinement 0 "
                    "--pivoting-perturbation 13 "
                    "--scaling 0 "
                    "--transpose-matrix 0 "
                    "--weighted-matching 0 "
                    "--nnz-factor -1 "
                    "--pivoting-type 0 "
                    "--matrix-checker 0 "
                    "--partial-solve 0 "
                    "--zero-based-indexing 0 "
                    "--schur-complement 0 "
                    "--out-of-core 0 ",
                    solver);
    }
}

void distributed_pardiso() {
    const auto& comm_world{mpl::environment::comm_world()};

    blacs_env<>::do_not_manage_mpi();

    constexpr int_t N = 12, NRHS = 2;

    const auto size = static_cast<int_t>(comm_world.size());
    const auto rank = static_cast<int_t>(comm_world.rank());

    if(size > N) return;

    const auto block = N / size;
    const auto remainder = N % size;

    const auto local_n = block + (rank < remainder ? 1 : 0);
    const auto begin = rank * block + std::min(rank, remainder);

    std::vector<int_t> ia(local_n + 1), ja;
    std::vector<double> a;

    for(int_t i = 0; i < local_n; ++i) {
        const auto row = begin + i;

        ia[i] = static_cast<int_t>(ja.size()) + 1;

        if(row > 0) {
            ja.push_back(row);
            a.push_back(-1.);
        }

        ja.push_back(row + 1);
        a.push_back(4.);

        if(row + 1 < N) {
            ja.push_back(row + 2);
            a.push_back(-1.);
        }
    }
    ia[local_n] = static_cast<int_t>(ja.size()) + 1;

    const auto rhs = [](const int_t row) {
        auto value = 4.;
        if(row > 0) value -= 1.;
        if(row + 1 < N) value -= 1.;
        return value;
    };

    std::vector<double> b;
    if(0 == rank) {
        b.resize(N * NRHS);
        for(int_t K = 0; K < NRHS; ++K)
            for(int_t I = 0; I < N; ++I) b[I + K * N] = rhs(I);
    }

    auto solver = pardiso<double, int_t, distribution_category::distributed_matrix>(matrix_type::real_and_nonsymmetric);

    const auto info = solver.solve({N, local_n, static_cast<int_t>(ja.size()), ia.data(), ja.data(), a.data()}, {N, NRHS, 0 == rank ? b.data() : nullptr});

    if(0 == rank) {
        REQUIRE(info == 0);
        for(const auto value : b) REQUIRE(std::abs(value - 1.) < 1e-10);
    }
}

#ifdef EZP_ENABLE_TEST
TEST_CASE("Distributed PARDISO", "[Sparse Solver]") {
#else
void distributed_dpardiso() {
#endif
    distributed_pardiso();
}

#ifdef EZP_ENABLE_TEST
TEST_CASE("Random PARDISO", "[Sparse Solver]") {
#else
void random_dpardiso() {
#endif
    random_pardiso<double>();
}

#ifdef EZP_ENABLE_TEST
TEST_CASE("Random SPARDISO", "[Sparse Solver]") {
#else
void random_spardiso() {
#endif
    random_pardiso<float>();
}

#ifdef EZP_ENABLE_TEST
TEST_CASE("Random ZPARDISO", "[Sparse Solver]") {
#else
void random_zpardiso() {
#endif
    random_pardiso<complex16>();
}

#ifdef EZP_ENABLE_TEST
TEST_CASE("Random CPARDISO", "[Sparse Solver]") {
#else
void random_cpardiso() {
#endif
    random_pardiso<complex8>();
}

#ifndef EZP_ENABLE_TEST
int main(const int argc, const char* argv[]) {
    if(argc <= 1) {
        volatile int i = 0;
        while(0 == i) std::this_thread::sleep_for(seconds(10));
    }
    else REPEAT = static_cast<int>(std::strtol(argv[1], nullptr, 10));

    distributed_dpardiso();
    random_dpardiso();
    random_spardiso();
    random_zpardiso();
    random_cpardiso();

    return 0;
}
#endif
#elif !defined(EZP_ENABLE_TEST)
int main() { return 0; }
#endif
