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
#include <ezp/pgesvx.hpp>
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

template<data_t DT, char FCT = 'N', char ODER = 'R'> auto random_pgesvx() {
    using solver_t = pgesvx<DT, int_t, FCT, ODER>;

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
                A[IDX(I, I)] = 2.f * dist_v(gen) + 2.f;
                for(auto J = I + 1; J < std::min(N, I + 2); ++J) A[IDX(I, J)] = dist_v(gen);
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

#ifdef EZP_ENABLE_TEST
TEST_CASE("Random PDGESVX", "[Expert Solver]") {
#else
void random_pdgesvx() {
#endif
    random_pgesvx<double>();
}

#ifdef EZP_ENABLE_TEST
TEST_CASE("Random PDGESVXC", "[Expert Solver]") {
#else
void random_pdgesvx_c() {
#endif
    random_pgesvx<double, 'N', 'C'>();
}

#ifdef EZP_ENABLE_TEST
TEST_CASE("Random PSGESVX", "[Expert Solver]") {
#else
void random_psgesvx() {
#endif
    random_pgesvx<float>();
}

#ifdef EZP_ENABLE_TEST
TEST_CASE("Random PSGESVXC", "[Expert Solver]") {
#else
void random_psgesvx_c() {
#endif
    random_pgesvx<float, 'N', 'C'>();
}

#ifdef EZP_ENABLE_TEST
TEST_CASE("Random PZGESVX", "[Expert Solver]") {
#else
void random_pzgesvx() {
#endif
    random_pgesvx<complex16>();
}

#ifdef EZP_ENABLE_TEST
TEST_CASE("Random PZGESVXC", "[Expert Solver]") {
#else
void random_pzgesvx_c() {
#endif
    random_pgesvx<complex16, 'N', 'C'>();
}

#ifdef EZP_ENABLE_TEST
TEST_CASE("Random PCGESVX", "[Expert Solver]") {
#else
void random_pcgesvx() {
#endif
    random_pgesvx<complex8>();
}

#ifdef EZP_ENABLE_TEST
TEST_CASE("Random PCGESVXC", "[Expert Solver]") {
#else
void random_pcgesvx_c() {
#endif
    random_pgesvx<complex8, 'N', 'C'>();
}

#ifndef EZP_ENABLE_TEST
int main(const int argc, const char* argv[]) {
    if(argc <= 1) {
        volatile int i = 0;
        while(0 == i) std::this_thread::sleep_for(seconds(10));
    }
    else REPEAT = static_cast<int>(std::strtol(argv[1], nullptr, 10));

    random_pdgesvx();
    random_pdgesvx_c();
    random_psgesvx();
    random_psgesvx_c();
    random_pzgesvx();
    random_pzgesvx_c();
    random_pcgesvx();
    random_pcgesvx_c();

    return 0;
}
#endif
