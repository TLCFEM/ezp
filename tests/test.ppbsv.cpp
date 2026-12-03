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
#include <ezp/ppbsv.hpp>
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

template<data_t DT, char UL = 'L'> auto random_ppbsv() {
    using solver_t = ppbsv<DT, int_t, UL>;

    const auto& env = get_env<int_t>();

    const auto context = blacs_context<int_t>();

    auto band = std::uniform_int_distribution(1, 10);

    for(auto K = 0; K < REPEAT; ++K) {
        const auto seed = context.amx(static_cast<int_t>(duration_cast<nanoseconds>(system_clock::now().time_since_epoch()).count()));
        std::mt19937 gen(seed);

        const auto KLU = band(gen);
        const auto NRHS = band(gen);
        const auto LDA = KLU + 1;
        const auto N = std::uniform_int_distribution(LDA, 100)(gen);

        if(0 == env.rank()) printf("Seed: %d, N: %d, KLU: %d, NRHS: %d\n", seed, N, KLU, NRHS);

        const auto IDX = typename solver_t::indexer{N, KLU};

        std::vector<DT> A, B, RHS, XEXACT;

        if(0 == env.rank()) {
            A.resize(N * LDA, DT{0.});
            B.resize(N * NRHS, DT{0.});
            RHS.resize(N * NRHS);
            XEXACT.resize(N * NRHS);

            std::uniform_real_distribution dist_v(0.f, 1.f);
            std::uniform_real_distribution dist_x(-1.f, 1.f);

            // Fill the stored triangle of a diagonally dominant symmetric band matrix.
            for(auto I = 0; I < N; ++I) {
                A[IDX(I, I)] = 10.f * dist_v(gen) + 10.f;
                for(auto J = I + 1; J < std::min(N, I + KLU + 1); ++J)
                    if(const auto position = IDX(I, J); position >= 0) A[position] = dist_v(gen);
            }

            // Pick a known exact solution and form `B = A * XEXACT` from band storage.
            const auto A_FULL = rebuild_full_symm_band<DT, UL>(A, IDX, N);
            for(auto& x : XEXACT) x = dist_x(gen);
            for(auto C = 0; C < NRHS; ++C)
                for(auto I = 0; I < N; ++I) {
                    DT sum{0};
                    for(auto J = 0; J < N; ++J) sum += A_FULL[I + J * N] * XEXACT[J + C * N];
                    B[I + C * N] = RHS[I + C * N] = sum;
                }
        }

        const auto info = solver_t().solve({N, N, KLU, A.data()}, {N, NRHS, B.data()});

        if(0 == env.rank()) {
            REQUIRE(info == 0);
            // After the solve, `B` holds the computed solution `X`.
            const auto A_FULL = rebuild_full_symm_band<DT, UL>(A, IDX, N);
            const auto res = full_residual(A_FULL, B, RHS, N, NRHS);
            REQUIRE(res < residual_tol<DT>());
            printf("Relative residual: %e\n", static_cast<double>(res));
        }
    }
}

/**
 * @brief Checks the determinant against a band matrix built from its known Cholesky factor.
 *
 * The matrix is assembled in reverse order, `A = L * L^H`, with a lower band `L`.
 * This makes `det(A) = (prod(diag(L)))^2` known in advance. The size, bandwidth and
 * entries are randomized; the diagonal of `L` is kept real and positive so that
 * `A` is Hermitian positive definite.
 */
template<data_t DT, char UL = 'L'> auto random_det_ppbsv() {
    using solver_t = ppbsv<DT, int_t, UL>;
    using R = work_t<DT>;

    const auto& env = get_env<int_t>();

    const auto context = blacs_context<int_t>();

    auto band = std::uniform_int_distribution(1, 10);

    for(auto K = 0; K < REPEAT; ++K) {
        const auto seed = context.amx(static_cast<int_t>(duration_cast<nanoseconds>(system_clock::now().time_since_epoch()).count()));
        std::mt19937 gen(seed);

        const auto KLU = band(gen);
        const auto N = std::uniform_int_distribution(KLU + 1, 100)(gen);

        if(0 == env.rank()) printf("Seed: %d, N: %d, KLU: %d\n", seed, N, KLU);

        const auto LDA = KLU + 1;

        const auto IDX = typename solver_t::indexer{N, KLU};

        std::vector<DT> A, B, L;

        R expected_factor{1};

        if(0 == env.rank()) {
            A.resize(N * LDA, DT{0});
            B.resize(N, DT{1});
            L.resize(N * LDA, DT{0});

            for(auto I = 0; I < N; ++I) {
                const auto diagonal = std::uniform_real_distribution<R>(R{1}, R{1.25})(gen);
                L[IDX(I, I)] = DT{diagonal};
                expected_factor *= diagonal;
                for(auto J = std::max(0, I - KLU); J < I; ++J) L[IDX(I, J)] = random_value<DT>(gen, R{-0.05}, R{0.05});
            }

            // Assemble the stored triangle of `A = L * L^H` in reverse order.
            for(auto I = 0; I < N; ++I)
                for(auto J = std::max(0, I - KLU); J <= I; ++J) {
                    DT sum{0};
                    for(auto M = std::max(0, I - KLU); M <= J; ++M) sum += L[IDX(I, M)] * conjugate(L[IDX(J, M)]);
                    if constexpr('L' == UL) A[IDX(I, J)] = sum;
                    else A[IDX(J, I)] = conjugate(sum);
                }
        }

        const auto expected = DT{expected_factor * expected_factor};

        auto solver = solver_t();

        const auto info = solver.solve({N, N, KLU, A.data()}, {N, 1, B.data()});
        const auto det = solver.det();

        if(0 == env.rank()) {
            REQUIRE(info == 0);
            const auto res = determinant_residual(det, expected);
            REQUIRE(res < determinant_tol<DT>());
            if constexpr(floating_t<DT>) REQUIRE(det > DT{0});
            printf("Determinant relative error: %e\n", static_cast<double>(res));
        }
    }
}

template<data_t DT, char UL = 'L'> auto known_ppbsv(const int_t n, const DT diag, const DT off, const DT expected) {
    using solver_t = ppbsv<DT, int_t, UL>;

    const auto& env = get_env<int_t>();

    constexpr int_t KLU = 1;
    const auto IDX = typename solver_t::indexer{n, KLU};

    std::vector<DT> A, B;

    if(0 == env.rank()) {
        A.resize(n * (KLU + 1), DT{0.});
        B.resize(n, DT{1.});

        for(auto I = int_t{0}; I < n; ++I) {
            A[IDX(I, I)] = diag;
            if(I > 0) A[IDX(I, I - 1)] = off;
        }
    }

    auto solver = solver_t();
    const auto info = solver.solve({n, n, KLU, A.data()}, {n, 1, B.data()});

    // det() and sign_det() are collective and must be called on every process.
    const auto det = solver.det();

    auto sign = 0;
    if constexpr(floating_t<DT>) sign = solver.sign_det();

    if(0 == env.rank()) {
        REQUIRE(info == 0);
        REQUIRE(std::abs(det - expected) < residual_tol<DT>() * std::max(1., static_cast<double>(std::abs(expected))));
        if constexpr(floating_t<DT>) REQUIRE(sign == (expected > DT{0.} ? 1 : -1));
        printf("Known PDPBSV: det=%e (expected %e)\n", static_cast<double>(std::abs(det)), static_cast<double>(std::abs(expected)));
    }
}

#ifdef EZP_ENABLE_TEST
TEST_CASE("Known PDPBSV", "[Simple Solver][Known]") {
#else
void known_pdpbsv() {
#endif
    known_ppbsv<double>(12, 2., 1., 13.);
    known_ppbsv<double, 'U'>(12, 2., 1., 13.);
}

#ifdef EZP_ENABLE_TEST
TEST_CASE("Known PSPBSV", "[Simple Solver][Known]") {
#else
void known_pspbsv() {
#endif
    known_ppbsv<float>(12, 2.f, 1.f, 13.f);
    known_ppbsv<float, 'U'>(12, 2.f, 1.f, 13.f);
}

#ifdef EZP_ENABLE_TEST
TEST_CASE("Known PZPBSV", "[Simple Solver][Known]") {
#else
void known_pzpbsv() {
#endif
    known_ppbsv<complex16>(12, complex16{2., 0.}, complex16{1., 0.}, complex16{13., 0.});
    known_ppbsv<complex16, 'U'>(12, complex16{2., 0.}, complex16{1., 0.}, complex16{13., 0.});
}

#ifdef EZP_ENABLE_TEST
TEST_CASE("Known PCPBSV", "[Simple Solver][Known]") {
#else
void known_pcpbsv() {
#endif
    known_ppbsv<complex8>(12, complex8{2.f, 0.f}, complex8{1.f, 0.f}, complex8{13.f, 0.f});
    known_ppbsv<complex8, 'U'>(12, complex8{2.f, 0.f}, complex8{1.f, 0.f}, complex8{13.f, 0.f});
}

#ifdef EZP_ENABLE_TEST
TEST_CASE("Random PDPBSV", "[Simple Solver]") {
#else
void random_pdpbsv() {
#endif
    random_ppbsv<double>();
}

#ifdef EZP_ENABLE_TEST
TEST_CASE("Random PDPBSVU", "[Simple Solver]") {
#else
void random_pdpbsv_u() {
#endif
    random_ppbsv<double, 'U'>();
}

#ifdef EZP_ENABLE_TEST
TEST_CASE("Random PSPBSV", "[Simple Solver]") {
#else
void random_pspbsv() {
#endif
    random_ppbsv<float>();
}

#ifdef EZP_ENABLE_TEST
TEST_CASE("Random PSPBSVU", "[Simple Solver]") {
#else
void random_pspbsv_u() {
#endif
    random_ppbsv<float, 'U'>();
}

#ifdef EZP_ENABLE_TEST
TEST_CASE("Random PZPBSV", "[Simple Solver]") {
#else
void random_pzpbsv() {
#endif
    random_ppbsv<complex16>();
}

#ifdef EZP_ENABLE_TEST
TEST_CASE("Random PZPBSVU", "[Simple Solver]") {
#else
void random_pzpbsv_u() {
#endif
    random_ppbsv<complex16, 'U'>();
}

#ifdef EZP_ENABLE_TEST
TEST_CASE("Random PCPBSV", "[Simple Solver]") {
#else
void random_pcpbsv() {
#endif
    random_ppbsv<complex8>();
}

#ifdef EZP_ENABLE_TEST
TEST_CASE("Random PCPBSVU", "[Simple Solver]") {
#else
void random_pcpbsv_u() {
#endif
    random_ppbsv<complex8, 'U'>();
}

#ifdef EZP_ENABLE_TEST
TEST_CASE("Random Determinant PDPBSV", "[Simple Solver]") {
#else
void random_det_pdpbsv() {
#endif
    random_det_ppbsv<double>();
}

#ifdef EZP_ENABLE_TEST
TEST_CASE("Random Determinant PDPBSVU", "[Simple Solver]") {
#else
void random_det_pdpbsv_u() {
#endif
    random_det_ppbsv<double, 'U'>();
}

#ifdef EZP_ENABLE_TEST
TEST_CASE("Random Determinant PSPBSV", "[Simple Solver]") {
#else
void random_det_pspbsv() {
#endif
    random_det_ppbsv<float>();
}

#ifdef EZP_ENABLE_TEST
TEST_CASE("Random Determinant PSPBSVU", "[Simple Solver]") {
#else
void random_det_pspbsv_u() {
#endif
    random_det_ppbsv<float, 'U'>();
}

#ifdef EZP_ENABLE_TEST
TEST_CASE("Random Determinant PZPBSV", "[Simple Solver]") {
#else
void random_det_pzpbsv() {
#endif
    random_det_ppbsv<complex16>();
}

#ifdef EZP_ENABLE_TEST
TEST_CASE("Random Determinant PZPBSVU", "[Simple Solver]") {
#else
void random_det_pzpbsv_u() {
#endif
    random_det_ppbsv<complex16, 'U'>();
}

#ifdef EZP_ENABLE_TEST
TEST_CASE("Random Determinant PCPBSV", "[Simple Solver]") {
#else
void random_det_pcpbsv() {
#endif
    random_det_ppbsv<complex8>();
}

#ifdef EZP_ENABLE_TEST
TEST_CASE("Random Determinant PCPBSVU", "[Simple Solver]") {
#else
void random_det_pcpbsv_u() {
#endif
    random_det_ppbsv<complex8, 'U'>();
}

#ifndef EZP_ENABLE_TEST
int main(const int argc, const char* argv[]) {
    if(argc <= 1) {
        volatile int i = 0;
        while(0 == i) std::this_thread::sleep_for(seconds(10));
    }
    else REPEAT = static_cast<int>(std::strtol(argv[1], nullptr, 10));

    known_pdpbsv();
    known_pspbsv();
    known_pzpbsv();
    known_pcpbsv();

    random_det_pdpbsv();
    random_det_pdpbsv_u();
    random_det_pspbsv();
    random_det_pspbsv_u();
    random_det_pzpbsv();
    random_det_pzpbsv_u();
    random_det_pcpbsv();
    random_det_pcpbsv_u();

    random_pdpbsv();
    random_pdpbsv_u();
    random_pspbsv();
    random_pspbsv_u();
    random_pzpbsv();
    random_pzpbsv_u();
    random_pcpbsv();
    random_pcpbsv_u();

    return 0;
}
#endif
