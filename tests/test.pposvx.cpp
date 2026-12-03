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
#include <cmath>
#include <cstdlib>
#include <ezp/pposvx.hpp>
#include <random>
#include <thread>

#include "check.hpp"

using namespace ezp;
using namespace ezp::test;
using namespace std::chrono;

#ifdef EZP_ENABLE_TEST
#include <catch2/catchy.hpp>
#else
#define REQUIRE(...) \
    do { (void)(__VA_ARGS__); } while(false)
#endif

static auto REPEAT = 10;

template<data_t DT, char ODER = 'R'> auto random_pposvx() {
    using solver_t = pposvx<DT, int_t, 'L', ODER>;

    const auto& env = get_env<int_t>();

    const auto context = blacs_context<int_t>();

    for(auto K = 0; K < REPEAT; ++K) {
        const auto seed = context.amx(static_cast<int_t>(duration_cast<nanoseconds>(system_clock::now().time_since_epoch()).count()));
        std::mt19937 gen(seed);

        const auto NRHS = std::uniform_int_distribution(1, 10)(gen);
        const auto N = std::uniform_int_distribution(NRHS + 1, 100)(gen);

        if(0 == env.rank()) printf("Seed: %d, N: %d, NRHS: %d\n", seed, N, NRHS);

        const auto IDX = typename solver_t::indexer{N};

        std::vector<DT> A, B, RHS, XEXACT;

        if(0 == env.rank()) {
            A.resize(N * N, DT{0.});
            B.resize(N * NRHS, DT{0.});
            RHS.resize(N * NRHS);
            XEXACT.resize(N * NRHS);

            std::uniform_real_distribution dist_v(1.f, 2.f);
            std::uniform_real_distribution dist_x(-1.f, 1.f);

            for(auto I = 0; I < N; ++I) {
                A[IDX(I, I)] = 10.f * dist_v(gen);
                for(auto J = I + 1; J < std::min(N, I + 2); ++J) A[IDX(I, J)] = A[IDX(J, I)] = dist_v(gen);
            }

            // Pick a known exact solution and form `B = A * XEXACT`.
            for(auto& x : XEXACT) x = dist_x(gen);
            for(auto C = 0; C < NRHS; ++C)
                for(auto I = 0; I < N; ++I) {
                    DT sum{0};
                    for(auto J = 0; J < N; ++J) sum += A[IDX(I, J)] * XEXACT[J + C * N];
                    B[I + C * N] = RHS[I + C * N] = sum;
                }
        }

        const auto info = solver_t().solve({N, N, A.data()}, {N, NRHS, B.data()});

        if(0 == env.rank()) {
            REQUIRE(info == 0);
            // After the solve, `B` holds the computed solution `X`.
            const auto res = full_residual(A, B, RHS, N, NRHS);
            REQUIRE(res < residual_tol<DT>());
            printf("Relative residual: %e\n", static_cast<double>(res));
        }
    }
}

#ifndef EZP_MKL
template<data_t DT, char UL = 'L'> auto known_pposvx() {
    using solver_t = pposvx<DT, int_t, UL>;

    const auto& env = get_env<int_t>();

    constexpr int_t N{2};

    const auto IDX = typename solver_t::indexer{N};

    std::vector<DT> A, B;
    const std::vector<DT> XEXACT(N, DT{1.});

    if(0 == env.rank()) {
        A.resize(N * N, DT{0.});
        B.resize(N, DT{0.});

        // Badly scaled SPD matrix with det = 1. Equilibration scales both rows
        // and columns, so the determinant must be corrected for SR and SC.
        A[IDX(0, 0)] = DT{1000};
        A[IDX(0, 1)] = DT{1};
        A[IDX(1, 0)] = DT{1};
        A[IDX(1, 1)] = DT{0.002};

        for(auto I = int_t{0}; I < N; ++I)
            for(auto J = int_t{0}; J < N; ++J) B[I] += A[IDX(I, J)] * XEXACT[J];
    }

    auto solver = solver_t();
    const auto info = solver.solve({N, N, A.data()}, {N, 1, B.data()});

    // det() and sign_det() are collective and must be called on every process.
    const auto det = solver.det();

    auto sign = 0;
    if constexpr(floating_t<DT>) sign = solver.sign_det();

    if(0 == env.rank()) {
        REQUIRE(info == 0);
        REQUIRE(std::abs(det - DT{1}) < residual_tol<DT>());
        if constexpr(floating_t<DT>) REQUIRE(sign == 1);
        printf("Known PDPOSVX: det=%e (expected 1)\n", static_cast<double>(std::abs(det)));
    }
}

#ifdef EZP_ENABLE_TEST
TEST_CASE("Known PDPOSVX", "[Expert Solver][Known]") {
#else
void known_pdposvx() {
#endif
    known_pposvx<double>();
    known_pposvx<double, 'U'>();
}

#ifdef EZP_ENABLE_TEST
TEST_CASE("Known PSPOSVX", "[Expert Solver][Known]") {
#else
void known_psposvx() {
#endif
    known_pposvx<float>();
    known_pposvx<float, 'U'>();
}

#ifdef EZP_ENABLE_TEST
TEST_CASE("Known PZPOSVX", "[Expert Solver][Known]") {
#else
void known_pzposvx() {
#endif
    known_pposvx<complex16>();
    known_pposvx<complex16, 'U'>();
}

#ifdef EZP_ENABLE_TEST
TEST_CASE("Known PCPOSVX", "[Expert Solver][Known]") {
#else
void known_pcposvx() {
#endif
    known_pposvx<complex8>();
}
#endif

#ifdef EZP_ENABLE_TEST
TEST_CASE("Random PDPOSVX", "[Expert Solver]") {
#else
void random_pdposvx() {
#endif
    random_pposvx<double>();
}

#ifdef EZP_ENABLE_TEST
TEST_CASE("Random PDPOSVXC", "[Expert Solver]") {
#else
void random_pdposvx_c() {
#endif
    random_pposvx<double, 'C'>();
}

#ifdef EZP_ENABLE_TEST
TEST_CASE("Random PSPOSVX", "[Expert Solver]") {
#else
void random_psposvx() {
#endif
    random_pposvx<float>();
}

#ifdef EZP_ENABLE_TEST
TEST_CASE("Random PSPOSVXC", "[Expert Solver]") {
#else
void random_psposvx_c() {
#endif
    random_pposvx<float, 'C'>();
}

#ifdef EZP_ENABLE_TEST
TEST_CASE("Random PZPOSVX", "[Expert Solver]") {
#else
void random_pzposvx() {
#endif
    random_pposvx<complex16>();
}

#ifdef EZP_ENABLE_TEST
TEST_CASE("Random PZPOSVXC", "[Expert Solver]") {
#else
void random_pzposvx_c() {
#endif
    random_pposvx<complex16, 'C'>();
}

#ifdef EZP_ENABLE_TEST
TEST_CASE("Random PCPOSVX", "[Expert Solver]") {
#else
void random_pcposvx() {
#endif
    random_pposvx<complex8>();
}

#ifdef EZP_ENABLE_TEST
TEST_CASE("Random PCPOSVXC", "[Expert Solver]") {
#else
void random_pcposvx_c() {
#endif
    random_pposvx<complex8, 'C'>();
}

#ifndef EZP_ENABLE_TEST
int main(const int argc, const char* argv[]) {
    if(argc <= 1) {
        volatile int i = 0;
        while(0 == i) std::this_thread::sleep_for(seconds(10));
    }
    else REPEAT = static_cast<int>(std::strtol(argv[1], nullptr, 10));

#ifndef EZP_MKL
    known_pdposvx();
    known_psposvx();
    known_pzposvx();
    known_pcposvx();
#endif

    random_pdposvx();
    random_pdposvx_c();
    random_psposvx();
    random_psposvx_c();
    random_pzposvx();
    random_pzposvx_c();
    random_pcposvx();
    random_pcposvx_c();

    return 0;
}
#endif
