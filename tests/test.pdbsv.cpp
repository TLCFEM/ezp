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
#include <ezp/pdbsv.hpp>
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

template<data_t DT> auto random_pdbsv() {
    using solver_t = pdbsv<DT, int_t>;

    const auto& env = get_env<int_t>();

    const auto context = blacs_context<int_t>();

    auto band = std::uniform_int_distribution(1, 10);

    for(auto K = 0; K < REPEAT; ++K) {
        const auto seed = context.amx(static_cast<int_t>(duration_cast<nanoseconds>(system_clock::now().time_since_epoch()).count()));
        std::mt19937 gen(seed);

        const auto KL = band(gen);
        const auto KU = band(gen);
        const auto NRHS = band(gen);
        const auto N = std::uniform_int_distribution(std::max(KL, KU) + 1, 100)(gen);

        if(0 == env.rank()) printf("Seed: %d, N: %d, KL: %d, KU: %d, NRHS: %d\n", seed, N, KL, KU, NRHS);

        const auto LDA = KL + KU + 1;

        const auto IDX = typename solver_t::indexer{N, KL, KU};

        std::vector<DT> A, B, RHS, XEXACT;

        if(0 == env.rank()) {
            A.resize(N * LDA, DT{0.});
            B.resize(N * NRHS, DT{0.});
            RHS.resize(N * NRHS);
            XEXACT.resize(N * NRHS);

            std::uniform_real_distribution dist_v(0.f, 1.f);
            std::uniform_real_distribution dist_x(-1.f, 1.f);

            for(auto I = 0; I < N; ++I) A[IDX(I, I)] = 10.f * dist_v(gen) + 10.f;

            std::uniform_int_distribution dist_idx(0, N - 1);

            for(auto I = 0; I < N * N; ++I)
                if(const auto position = IDX(dist_idx(gen), dist_idx(gen)); position >= 0) A[position] += dist_v(gen);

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
}

/**
 * @brief Checks the determinant against a band matrix built from its known LU factors.
 *
 * The matrix is assembled in reverse order, `A = L * U`, with a unit lower band
 * `L` and an upper band `U`. This makes `det(A) = prod(diag(U))` known in advance.
 * The size, bandwidths and entries are randomized; the entries are kept small so
 * that the un-pivoted factorization remains stable.
 */
template<data_t DT> auto random_det_pdbsv() {
    using solver_t = pdbsv<DT, int_t>;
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

        const auto LDA = KL + KU + 1;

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

template<data_t DT> auto known_pdbsv(const int_t n, const DT diag, const DT off, const DT expected) {
    using solver_t = pdbsv<DT, int_t>;

    const auto& env = get_env<int_t>();

    constexpr int_t KL = 1, KU = 1;

    const auto IDX = typename solver_t::indexer{n, KL, KU};

    std::vector<DT> A, B;

    if(0 == env.rank()) {
        A.resize(n * (KL + KU + 1), DT{0.});
        B.resize(n, DT{0.});

        for(auto I = int_t{0}; I < n; ++I) {
            A[IDX(I, I)] = diag;
            if(I > 0) A[IDX(I, I - 1)] = off;
            if(I + 1 < n) A[IDX(I, I + 1)] = off;
            B[I] = DT{1.};
        }
    }

    auto solver = solver_t(env.size());
    const auto info = solver.solve({n, n, KL, KU, A.data()}, {n, 1, B.data()});

    // det() and sign_det() are collective and must be called on every process.
    const auto det = solver.det();

    auto sign = 0;
    if constexpr(floating_t<DT>) sign = solver.sign_det();

    if(0 == env.rank()) {
        REQUIRE(info == 0);
        REQUIRE(std::abs(det - expected) < residual_tol<DT>() * std::max(1., static_cast<double>(std::abs(expected))));
        if constexpr(floating_t<DT>) REQUIRE(sign == (expected > DT{0.} ? 1 : -1));
        printf("Known PDDBSV: det=%e (expected %e)\n", static_cast<double>(std::abs(det)), static_cast<double>(std::abs(expected)));
    }
}

#ifdef EZP_ENABLE_TEST
TEST_CASE("Random PDDBSV", "[Simple Solver]") {
#else
void random_pddbsv() {
#endif
    random_pdbsv<double>();
}

#ifdef EZP_ENABLE_TEST
TEST_CASE("Random PSDBSV", "[Simple Solver]") {
#else
void random_psdbsv() {
#endif
    random_pdbsv<float>();
}

#ifdef EZP_ENABLE_TEST
TEST_CASE("Random PZDBSV", "[Simple Solver]") {
#else
void random_pzdbsv() {
#endif
    random_pdbsv<complex16>();
}

#ifdef EZP_ENABLE_TEST
TEST_CASE("Random PCDBSV", "[Simple Solver]") {
#else
void random_pcdbsv() {
#endif
    random_pdbsv<complex8>();
}

#ifdef EZP_ENABLE_TEST
TEST_CASE("Known PDDBSV", "[Simple Solver][Known]") {
    known_pdbsv<double>(12, 2., 1., 13.);
    known_pdbsv<double>(13, -2., 1., -14.);
}
#else
void known_pddbsv() {
    known_pdbsv<double>(12, 2., 1., 13.);
    known_pdbsv<double>(13, -2., 1., -14.);
}
#endif

#ifdef EZP_ENABLE_TEST
TEST_CASE("Known PSDBSV", "[Simple Solver][Known]") {
#else
void known_psdbsv() {
#endif
    known_pdbsv<float>(12, 2.f, 1.f, 13.f);
}

#ifdef EZP_ENABLE_TEST
TEST_CASE("Known PZDBSV", "[Simple Solver][Known]") {
#else
void known_pzdbsv() {
#endif
    known_pdbsv<complex16>(12, complex16{2., 0.}, complex16{1., 0.}, complex16{13., 0.});
}

#ifdef EZP_ENABLE_TEST
TEST_CASE("Known PCDBSV", "[Simple Solver][Known]") {
#else
void known_pcdbsv() {
#endif
    known_pdbsv<complex8>(12, complex8{2.f, 0.f}, complex8{1.f, 0.f}, complex8{13.f, 0.f});
}

#ifdef EZP_ENABLE_TEST
TEST_CASE("Random Determinant PDDBSV", "[Simple Solver]") {
#else
void random_det_pddbsv() {
#endif
    random_det_pdbsv<double>();
}

#ifdef EZP_ENABLE_TEST
TEST_CASE("Random Determinant PSDBSV", "[Simple Solver]") {
#else
void random_det_psdbsv() {
#endif
    random_det_pdbsv<float>();
}

#ifdef EZP_ENABLE_TEST
TEST_CASE("Random Determinant PZDBSV", "[Simple Solver]") {
#else
void random_det_pzdbsv() {
#endif
    random_det_pdbsv<complex16>();
}

#ifdef EZP_ENABLE_TEST
TEST_CASE("Random Determinant PCDBSV", "[Simple Solver]") {
#else
void random_det_pcdbsv() {
#endif
    random_det_pdbsv<complex8>();
}

#ifndef EZP_ENABLE_TEST
int main(const int argc, const char* argv[]) {
    if(argc <= 1) {
        volatile int i = 0;
        while(0 == i) std::this_thread::sleep_for(seconds(10));
    }
    else REPEAT = static_cast<int>(std::strtol(argv[1], nullptr, 10));

    random_pddbsv();
    random_psdbsv();
    random_pzdbsv();
    random_pcdbsv();

    known_pddbsv();
    known_psdbsv();
    known_pzdbsv();
    known_pcdbsv();

    random_det_pddbsv();
    random_det_psdbsv();
    random_det_pzdbsv();
    random_det_pcdbsv();

    return 0;
}
#endif
