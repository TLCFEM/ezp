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
#include <ezp/pgbsv.hpp>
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

template<data_t DT> auto random_pgbsv() {
    using solver_t = pgbsv<DT, int_t>;

    const auto& env = get_env<int_t>();

    const auto context = blacs_context<int_t>();

    auto band = std::uniform_int_distribution(1, 10);

    for(auto K = 0; K < REPEAT; ++K) {
        const auto seed = context.amn(static_cast<int_t>(duration_cast<nanoseconds>(system_clock::now().time_since_epoch()).count()));
        std::mt19937 gen(seed);

        const auto KL = band(gen);
        const auto KU = band(gen);
        const auto NRHS = band(gen);
        const auto N = std::uniform_int_distribution(std::max(KL, KU) + 1, 100)(gen);

        if(0 == env.rank()) printf("Seed: %d, N: %d, KL: %d, KU: %d, NRHS: %d\n", seed, N, KL, KU, NRHS);

        const auto LDA = 2 * (KL + KU) + 1;

        const auto IDX = typename solver_t::indexer{N, KL, KU};

        std::vector<DT> A, B, RHS, XEXACT;

        if(0 == env.rank()) {
            A.resize(N * LDA, DT{0.});
            B.resize(N * NRHS, DT{0.});
            RHS.resize(N * NRHS);
            XEXACT.resize(N * NRHS);

            std::uniform_real_distribution dist_v(0.f, 1.f);
            std::uniform_real_distribution dist_x(-1.f, 1.f);

            for(auto I = 0; I < N; ++I) {
                A[IDX(I, I)] = 10.f * dist_v(gen) + 10.f;
                for(auto J = std::max(0, I - KU); J < std::min(N, I + KL + 1); ++J)
                    if(I != J && IDX(I, J) >= 0) A[IDX(I, J)] = dist_v(gen);
            }

            // Pick a known exact solution and form `B = A * XEXACT` from band storage.
            for(auto& x : XEXACT) x = dist_x(gen);
            for(auto C = 0; C < NRHS; ++C)
                for(auto I = 0; I < N; ++I) {
                    DT sum{0};
                    for(auto J = 0; J < N; ++J)
                        if(const auto position = IDX(I, J); position >= 0) sum += A[position] * XEXACT[J + C * N];
                    B[I + C * N] = RHS[I + C * N] = sum;
                }
        }

        const auto info = solver_t().solve({N, N, KL, KU, A.data()}, {N, NRHS, B.data()});

        if(0 == env.rank()) {
            REQUIRE(info == 0);
            // After the solve, `B` holds the computed solution `X`.
            const auto A_FULL = rebuild_full_band(A, IDX, N);
            const auto res = full_residual(A_FULL, B, RHS, N, NRHS);
            REQUIRE(res < residual_tol<DT>());
            printf("Relative residual: %e\n", static_cast<double>(res));
        }
    }
};

/**
 * @brief Checks the determinant against a band matrix built from its known LU factors.
 *
 * The matrix is assembled in reverse order, `A = L * U`, with a unit lower band
 * `L` and an upper band `U`. This makes `det(A) = prod(diag(U))` known in advance,
 * independently of the pivoting performed by the solver. The size, bandwidths and
 * entries are randomized.
 */
template<data_t DT> auto random_det_pgbsv() {
    using solver_t = pgbsv<DT, int_t>;
    using R = work_t<DT>;

    const auto& env = get_env<int_t>();

    const auto context = blacs_context<int_t>();

    auto band = std::uniform_int_distribution(1, 10);

    for(auto K = 0; K < REPEAT; ++K) {
        const auto seed = context.amx(static_cast<int_t>(duration_cast<nanoseconds>(system_clock::now().time_since_epoch()).count()));
        std::mt19937 gen(seed);

        const auto KL = band(gen);
        const auto KU = band(gen);
        const auto N = std::uniform_int_distribution(std::max(KL, KU) + 1, 100)(gen);

        if(0 == env.rank()) printf("Seed: %d, N: %d, KL: %d, KU: %d\n", seed, N, KL, KU);

        const auto LDA = 2 * (KL + KU) + 1;

        const auto IDX = typename solver_t::indexer{N, KL, KU};

        std::vector<DT> A, B, L, U;

        DT expected{1};

        if(0 == env.rank()) {
            A.resize(N * LDA, DT{0});
            B.resize(N, DT{1});
            L.resize(N * LDA, DT{0});
            U.resize(N * LDA, DT{0});

            for(auto I = 0; I < N; ++I) {
                L[IDX(I, I)] = DT{1};
                for(auto J = std::max(0, I - KL); J < I; ++J) L[IDX(I, J)] = random_value<DT>(gen, R{-0.02}, R{0.02});
            }

            for(auto I = 0; I < N; ++I) {
                if constexpr(floating_t<DT>) {
                    const auto magnitude = std::uniform_real_distribution<R>(R{0.75}, R{1.25})(gen);
                    U[IDX(I, I)] = std::uniform_int_distribution<int>(0, 1)(gen) ? DT{magnitude} : DT{-magnitude};
                }
                else U[IDX(I, I)] = random_value<DT>(gen, R{0.75}, R{1.25});
                for(auto J = I + 1; J <= std::min(N - 1, I + KU); ++J) U[IDX(I, J)] = random_value<DT>(gen, R{-0.02}, R{0.02});
            }

            for(auto I = 0; I < N; ++I) expected *= U[IDX(I, I)];

            // Assemble the band of `A = L * U` in reverse order from the known factors.
            for(auto J = 0; J < N; ++J)
                for(auto I = std::max(0, J - KU); I <= std::min(N - 1, J + KL); ++I) {
                    DT sum{0};
                    for(auto M = std::max({0, I - KL, J - KU}); M <= std::min(I, J); ++M) sum += L[IDX(I, M)] * U[IDX(M, J)];
                    A[IDX(I, J)] = sum;
                }
        }

        auto solver = solver_t();

        const auto info = solver.solve({N, N, KL, KU, A.data()}, {N, 1, B.data()});
        const auto det = solver.det();

        if(0 == env.rank()) {
            REQUIRE(info == 0);
            const auto res = determinant_residual(det, expected);
            REQUIRE(res < determinant_tol<DT>());
            if constexpr(floating_t<DT>) REQUIRE((det > DT{0}) == (expected > DT{0}));
            printf("Determinant relative error: %e\n", static_cast<double>(res));
        }
    }
}

template<data_t DT> auto known_pgbsv() {
    using solver_t = pgbsv<DT, int_t>;

    const auto& env = get_env<int_t>();

    // A small band matrix that requires a row interchange, det = -44.
    {
        constexpr int_t N{3}, KL{1}, KU{1};

        const auto IDX = typename solver_t::indexer{N, KL, KU};

        std::vector<DT> A, B;

        if(0 == env.rank()) {
            A.resize(N * (2 * (KL + KU) + 1), DT{0.});
            B.resize(N, DT{1.});

            A[IDX(0, 0)] = DT{1};
            A[IDX(0, 1)] = DT{2};
            A[IDX(1, 0)] = DT{3};
            A[IDX(1, 1)] = DT{4};
            A[IDX(1, 2)] = DT{5};
            A[IDX(2, 1)] = DT{6};
            A[IDX(2, 2)] = DT{7};
        }

        auto solver = solver_t();
        const auto info = solver.solve({N, N, KL, KU, A.data()}, {N, 1, B.data()});

        // det() and sign_det() are collective and must be called on every process.
        const auto det = solver.det();

        auto sign = 0;
        if constexpr(floating_t<DT>) sign = solver.sign_det();

        if(0 == env.rank()) {
            REQUIRE(info == 0);
            REQUIRE(std::abs(det + DT{44}) < residual_tol<DT>() * 44.);
            if constexpr(floating_t<DT>) REQUIRE(sign == -1);
            printf("Known PDGBSV: det=%e (expected -44)\n", static_cast<double>(std::abs(det)));
        }
    }

    // A tridiagonal matrix with det = 5.
    {
        constexpr int_t N{4}, KL{1}, KU{1};

        const auto IDX = typename solver_t::indexer{N, KL, KU};

        std::vector<DT> A, B;

        if(0 == env.rank()) {
            A.resize(N * (2 * (KL + KU) + 1), DT{0.});
            B.resize(N, DT{1.});

            for(auto I = int_t{0}; I < N; ++I) {
                A[IDX(I, I)] = DT{2};
                if(I > 0) A[IDX(I, I - 1)] = DT{1};
                if(I + 1 < N) A[IDX(I, I + 1)] = DT{1};
            }
        }

        auto solver = solver_t();
        const auto info = solver.solve({N, N, KL, KU, A.data()}, {N, 1, B.data()});

        const auto det = solver.det();

        auto sign = 0;
        if constexpr(floating_t<DT>) sign = solver.sign_det();

        if(0 == env.rank()) {
            REQUIRE(info == 0);
            REQUIRE(std::abs(det - DT{5}) < residual_tol<DT>() * 5.);
            if constexpr(floating_t<DT>) REQUIRE(sign == 1);
            printf("Known PDGBSV: det=%e (expected 5)\n", static_cast<double>(std::abs(det)));
        }
    }
}

#ifdef EZP_ENABLE_TEST
TEST_CASE("Known PDGBSV", "[Simple Solver][Known]") {
#else
void known_pdgbsv() {
#endif
    known_pgbsv<double>();
}

#ifdef EZP_ENABLE_TEST
TEST_CASE("Known PSGBSV", "[Simple Solver][Known]") {
#else
void known_psgbsv() {
#endif
    known_pgbsv<float>();
}

#ifdef EZP_ENABLE_TEST
TEST_CASE("Known PZGBSV", "[Simple Solver][Known]") {
#else
void known_pzgbsv() {
#endif
    known_pgbsv<complex16>();
}

#ifdef EZP_ENABLE_TEST
TEST_CASE("Known PCGBSV", "[Simple Solver][Known]") {
#else
void known_pcgbsv() {
#endif
    known_pgbsv<complex8>();
}

#ifdef EZP_ENABLE_TEST
TEST_CASE("Random PDGBSV", "[Simple Solver]") {
#else
void random_pdgbsv() {
#endif
    random_pgbsv<double>();
}

#ifdef EZP_ENABLE_TEST
TEST_CASE("Random PSGBSV", "[Simple Solver]") {
#else
void random_psgbsv() {
#endif
    random_pgbsv<float>();
}

#ifdef EZP_ENABLE_TEST
TEST_CASE("Random PZGBSV", "[Simple Solver]") {
#else
void random_pzgbsv() {
#endif
    random_pgbsv<complex16>();
}

#ifdef EZP_ENABLE_TEST
TEST_CASE("Random PCGBSV", "[Simple Solver]") {
#else
void random_pcgbsv() {
#endif
    random_pgbsv<complex8>();
}

#ifdef EZP_ENABLE_TEST
TEST_CASE("Random Determinant PDGBSV", "[Simple Solver]") {
#else
void random_det_pdgbsv() {
#endif
    random_det_pgbsv<double>();
}

#ifdef EZP_ENABLE_TEST
TEST_CASE("Random Determinant PSGBSV", "[Simple Solver]") {
#else
void random_det_psgbsv() {
#endif
    random_det_pgbsv<float>();
}

#ifdef EZP_ENABLE_TEST
TEST_CASE("Random Determinant PZGBSV", "[Simple Solver]") {
#else
void random_det_pzgbsv() {
#endif
    random_det_pgbsv<complex16>();
}

#ifdef EZP_ENABLE_TEST
TEST_CASE("Random Determinant PCGBSV", "[Simple Solver]") {
#else
void random_det_pcgbsv() {
#endif
    random_det_pgbsv<complex8>();
}

#ifndef EZP_ENABLE_TEST
int main(const int argc, const char* argv[]) {
    if(argc <= 1) {
        volatile int i = 0;
        while(0 == i) std::this_thread::sleep_for(seconds(10));
    }
    else REPEAT = static_cast<int>(std::strtol(argv[1], nullptr, 10));

    known_pdgbsv();
    known_psgbsv();
    known_pzgbsv();
    known_pcgbsv();

    random_det_pdgbsv();
    random_det_psgbsv();
    random_det_pzgbsv();
    random_det_pcgbsv();

    random_pdgbsv();
    random_psgbsv();
    random_pzgbsv();
    random_pcgbsv();

    return 0;
}
#endif
