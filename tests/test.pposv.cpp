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
#include <ezp/pposv.hpp>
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

template<data_t DT, char UL = 'L', char ODER = 'R'> auto random_pposv() {
    using solver_t = pposv<DT, int_t, UL, ODER>;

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

            std::uniform_real_distribution dist_v(0.f, 1.f);
            std::uniform_real_distribution dist_x(-1.f, 1.f);

            for(auto I = 0; I < N; ++I) {
                A[IDX(I, I)] = DT{10.f + 10.f * dist_v(gen)};
                for(auto J = I + 1; J < std::min(N, I + 5); ++J) A[IDX(I, J)] = A[IDX(J, I)] = dist_v(gen);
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

/**
 * @brief Checks the determinant against a matrix built from its known Cholesky factor.
 *
 * The matrix is assembled in reverse order, `A = L * L^H`, with a lower triangular
 * `L`. This makes `det(A) = (prod(diag(L)))^2` known in advance. The size and the
 * entries are randomized; the diagonal of `L` is kept real and positive so that
 * `A` is Hermitian positive definite.
 */
template<data_t DT, char UL = 'L', char ODER = 'R'> auto random_det_pposv() {
    using solver_t = pposv<DT, int_t, UL, ODER>;
    using R = work_t<DT>;

    const auto& env = get_env<int_t>();

    const auto context = blacs_context<int_t>();

    for(auto K = 0; K < REPEAT; ++K) {
        const auto seed = context.amx(static_cast<int_t>(duration_cast<nanoseconds>(system_clock::now().time_since_epoch()).count()));
        std::mt19937 gen(seed);

        const auto N = std::uniform_int_distribution(1, 100)(gen);

        if(0 == env.rank()) printf("Seed: %d, N: %d\n", seed, N);

        const auto IDX = typename solver_t::indexer{N};

        std::vector<DT> A, B, L;

        R expected_factor{1};

        if(0 == env.rank()) {
            A.resize(N * N, DT{0});
            B.resize(N, DT{1});
            L.resize(N * N, DT{0});

            for(auto I = 0; I < N; ++I) {
                const auto diagonal = std::uniform_real_distribution<R>(R{1}, R{1.25})(gen);
                L[IDX(I, I)] = DT{diagonal};
                expected_factor *= diagonal;
                for(auto J = 0; J < I; ++J) L[IDX(I, J)] = random_value<DT>(gen, R{-0.25}, R{0.25});
            }

            // Assemble `A = L * L^H` in reverse order from the known factor.
            for(auto J = 0; J < N; ++J)
                for(auto I = 0; I < N; ++I) {
                    DT sum{0};
                    for(auto M = 0; M < N; ++M) sum += L[IDX(I, M)] * conjugate(L[IDX(J, M)]);
                    A[IDX(I, J)] = sum;
                }
        }

        const auto expected = DT{expected_factor * expected_factor};

        auto solver = solver_t();

        const auto info = solver.solve({N, N, A.data()}, {N, 1, B.data()});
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

template<data_t DT, char UL = 'L'> auto known_pposv(const int_t n, const DT diag, const DT off, const DT expected) {
    using solver_t = pposv<DT, int_t, UL>;

    const auto& env = get_env<int_t>();

    const auto IDX = typename solver_t::indexer{n};

    std::vector<DT> A, B;

    if(0 == env.rank()) {
        A.resize(n * n, DT{0.});
        B.resize(n, DT{1.});

        for(auto I = int_t{0}; I < n; ++I) {
            A[IDX(I, I)] = diag;
            if(I > 0) A[IDX(I, I - 1)] = A[IDX(I - 1, I)] = off;
        }
    }

    auto solver = solver_t();
    const auto info = solver.solve({n, n, A.data()}, {n, 1, B.data()});

    // det() and sign_det() are collective and must be called on every process.
    const auto det = solver.det();

    auto sign = 0;
    if constexpr(floating_t<DT>) sign = solver.sign_det();

    if(0 == env.rank()) {
        REQUIRE(info == 0);
        REQUIRE(std::abs(det - expected) < residual_tol<DT>() * std::max(1., static_cast<double>(std::abs(expected))));
        if constexpr(floating_t<DT>) REQUIRE(sign == (expected > DT{0.} ? 1 : -1));
        printf("Known PDPOSV: det=%e (expected %e)\n", static_cast<double>(std::abs(det)), static_cast<double>(std::abs(expected)));
    }
}

#ifdef EZP_ENABLE_TEST
TEST_CASE("Known PDPOSV", "[Simple Solver][Known]") {
#else
void known_pdposv() {
#endif
    known_pposv<double>(4, 4., 1., 209.);
    known_pposv<double, 'U'>(4, 4., 1., 209.);
}

#ifdef EZP_ENABLE_TEST
TEST_CASE("Known PSPOSV", "[Simple Solver][Known]") {
#else
void known_psposv() {
#endif
    known_pposv<float>(4, 4.f, 1.f, 209.f);
    known_pposv<float, 'U'>(4, 4.f, 1.f, 209.f);
}

#ifdef EZP_ENABLE_TEST
TEST_CASE("Known PZPOSV", "[Simple Solver][Known]") {
#else
void known_pzposv() {
#endif
    known_pposv<complex16>(4, complex16{4., 0.}, complex16{1., 0.}, complex16{209., 0.});
    known_pposv<complex16, 'U'>(4, complex16{4., 0.}, complex16{1., 0.}, complex16{209., 0.});
}

#ifdef EZP_ENABLE_TEST
TEST_CASE("Known PCPOSV", "[Simple Solver][Known]") {
#else
void known_pcposv() {
#endif
    known_pposv<complex8>(4, complex8{4.f, 0.f}, complex8{1.f, 0.f}, complex8{209.f, 0.f});
    known_pposv<complex8, 'U'>(4, complex8{4.f, 0.f}, complex8{1.f, 0.f}, complex8{209.f, 0.f});
}

#ifdef EZP_ENABLE_TEST
TEST_CASE("Random PDPOSV", "[Simple Solver]") {
#else
void random_pdposv() {
#endif
    random_pposv<double>();
}

#ifdef EZP_ENABLE_TEST
TEST_CASE("Random PDPOSVC", "[Simple Solver]") {
#else
void random_pdposv_c() {
#endif
    random_pposv<double, 'L', 'C'>();
}

#ifdef EZP_ENABLE_TEST
TEST_CASE("Random PDPOSVUC", "[Simple Solver]") {
#else
void random_pdposv_uc() {
#endif
    random_pposv<double, 'U', 'C'>();
}

#ifdef EZP_ENABLE_TEST
TEST_CASE("Random PSPOSV", "[Simple Solver]") {
#else
void random_psposv() {
#endif
    random_pposv<float>();
}

#ifdef EZP_ENABLE_TEST
TEST_CASE("Random PSPOSVC", "[Simple Solver]") {
#else
void random_psposv_c() {
#endif
    random_pposv<float, 'L', 'C'>();
}

#ifdef EZP_ENABLE_TEST
TEST_CASE("Random PSPOSVUC", "[Simple Solver]") {
#else
void random_psposv_uc() {
#endif
    random_pposv<float, 'U', 'C'>();
}

#ifdef EZP_ENABLE_TEST
TEST_CASE("Random PZPOSV", "[Simple Solver]") {
#else
void random_pzposv() {
#endif
    random_pposv<complex16>();
}

#ifdef EZP_ENABLE_TEST
TEST_CASE("Random PZPOSVC", "[Simple Solver]") {
#else
void random_pzposv_c() {
#endif
    random_pposv<complex16, 'L', 'C'>();
}

#ifdef EZP_ENABLE_TEST
TEST_CASE("Random PZPOSVUC", "[Simple Solver]") {
#else
void random_pzposv_uc() {
#endif
    random_pposv<complex16, 'U', 'C'>();
}

#ifdef EZP_ENABLE_TEST
TEST_CASE("Random PCPOSV", "[Simple Solver]") {
#else
void random_pcposv() {
#endif
    random_pposv<complex8>();
}

#ifdef EZP_ENABLE_TEST
TEST_CASE("Random PCPOSVC", "[Simple Solver]") {
#else
void random_pcposv_c() {
#endif
    random_pposv<complex8, 'L', 'C'>();
}

#ifdef EZP_ENABLE_TEST
TEST_CASE("Random PCPOSVUC", "[Simple Solver]") {
#else
void random_pcposv_uc() {
#endif
    random_pposv<complex8, 'U', 'C'>();
}

#ifdef EZP_ENABLE_TEST
TEST_CASE("Random Determinant PDPOSV", "[Simple Solver]") {
#else
void random_det_pdposv() {
#endif
    random_det_pposv<double>();
}

#ifdef EZP_ENABLE_TEST
TEST_CASE("Random Determinant PDPOSVC", "[Simple Solver]") {
#else
void random_det_pdposv_c() {
#endif
    random_det_pposv<double, 'L', 'C'>();
}

#ifdef EZP_ENABLE_TEST
TEST_CASE("Random Determinant PDPOSVUC", "[Simple Solver]") {
#else
void random_det_pdposv_uc() {
#endif
    random_det_pposv<double, 'U', 'C'>();
}

#ifdef EZP_ENABLE_TEST
TEST_CASE("Random Determinant PSPOSV", "[Simple Solver]") {
#else
void random_det_psposv() {
#endif
    random_det_pposv<float>();
}

#ifdef EZP_ENABLE_TEST
TEST_CASE("Random Determinant PSPOSVC", "[Simple Solver]") {
#else
void random_det_psposv_c() {
#endif
    random_det_pposv<float, 'L', 'C'>();
}

#ifdef EZP_ENABLE_TEST
TEST_CASE("Random Determinant PSPOSVUC", "[Simple Solver]") {
#else
void random_det_psposv_uc() {
#endif
    random_det_pposv<float, 'U', 'C'>();
}

#ifdef EZP_ENABLE_TEST
TEST_CASE("Random Determinant PZPOSV", "[Simple Solver]") {
#else
void random_det_pzposv() {
#endif
    random_det_pposv<complex16>();
}

#ifdef EZP_ENABLE_TEST
TEST_CASE("Random Determinant PZPOSVC", "[Simple Solver]") {
#else
void random_det_pzposv_c() {
#endif
    random_det_pposv<complex16, 'L', 'C'>();
}

#ifdef EZP_ENABLE_TEST
TEST_CASE("Random Determinant PZPOSVUC", "[Simple Solver]") {
#else
void random_det_pzposv_uc() {
#endif
    random_det_pposv<complex16, 'U', 'C'>();
}

#ifdef EZP_ENABLE_TEST
TEST_CASE("Random Determinant PCPOSV", "[Simple Solver]") {
#else
void random_det_pcposv() {
#endif
    random_det_pposv<complex8>();
}

#ifdef EZP_ENABLE_TEST
TEST_CASE("Random Determinant PCPOSVC", "[Simple Solver]") {
#else
void random_det_pcposv_c() {
#endif
    random_det_pposv<complex8, 'L', 'C'>();
}

#ifdef EZP_ENABLE_TEST
TEST_CASE("Random Determinant PCPOSVUC", "[Simple Solver]") {
#else
void random_det_pcposv_uc() {
#endif
    random_det_pposv<complex8, 'U', 'C'>();
}

#ifndef EZP_ENABLE_TEST
int main(const int argc, const char* argv[]) {
    if(argc <= 1) {
        volatile int i = 0;
        while(0 == i) std::this_thread::sleep_for(seconds(10));
    }
    else REPEAT = static_cast<int>(std::strtol(argv[1], nullptr, 10));

    known_pdposv();
    known_psposv();
    known_pzposv();
    known_pcposv();

    random_det_pdposv();
    random_det_pdposv_c();
    random_det_pdposv_uc();
    random_det_psposv();
    random_det_psposv_c();
    random_det_psposv_uc();
    random_det_pzposv();
    random_det_pzposv_c();
    random_det_pzposv_uc();
    random_det_pcposv();
    random_det_pcposv_c();
    random_det_pcposv_uc();

    random_pdposv();
    random_pdposv_c();
    random_pdposv_uc();
    random_psposv();
    random_psposv_c();
    random_psposv_uc();
    random_pzposv();
    random_pzposv_c();
    random_pzposv_uc();
    random_pcposv();
    random_pcposv_c();
    random_pcposv_uc();

    return 0;
}
#endif
