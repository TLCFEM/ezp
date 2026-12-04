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

// Extensive tests for the ezp::lis wrapper.
//
// The suite covers the two input layouts supported by the wrapper:
//
// - centralized input, where only the root process stores the CSR matrix and
//   the right-hand side, and
// - distributed input, where every process owns a contiguous block of rows.
//
// Both layouts are exercised with diagonal, symmetric positive definite and
// non-symmetric matrices, several right-hand sides, solver reuse, a broad set
// of LIS solver/preconditioner combinations, random systems with a known
// solution, and the wrapper's argument validation paths.
//
// LIS is iterative: `lis_solve` reports non-convergence through the solver
// state and still returns `LIS_SUCCESS`, so every successful solve is checked
// against the known solution and the componentwise residual rather than only
// against the return code.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <ezp/lis.hpp>
#include <random>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "check.hpp"

using namespace ezp;
using namespace std::chrono;

#ifdef EZP_ENABLE_TEST
#include <catch2/catchy.hpp>
#define TEST_CAPTURE(...) CAPTURE(__VA_ARGS__)
#else
#define REQUIRE(...) \
    do { (void)(__VA_ARGS__); } while(false)
#define TEST_CAPTURE(...) \
    do { (void)(__VA_ARGS__); } while(false)
#endif

static auto REPEAT = 10;

namespace {
    // mpl owns the MPI lifetime in this suite; stop BLACS from finalizing MPI a
    // second time when catch2 constructs a BLACS environment while parsing the
    // test filter.
    [[maybe_unused]] const auto init_blacs = [] {
        blacs_env<>::do_not_manage_mpi();
        return 0;
    }();

    // Tolerances used for the residual and the componentwise solution error.
    // LIS is configured with a tighter internal tolerance, so these are only a
    // guard against silently wrong results, not a convergence criterion.
    constexpr auto LIS_TOL = 1e-9;
    constexpr auto LIS_RANDOM_TOL = 1e-8;

    struct csr_data {
        int_t n{0};
        int_t local_n{0};
        std::vector<int_t> row_ptr, col_idx;
        std::vector<double> data;

        [[nodiscard]] auto nnz() const { return static_cast<int_t>(col_idx.size()); }
    };

    struct solve_result {
        LIS_INT info{LIS_ERR_ILL_ARG};
        std::vector<double> solution;
    };

    [[nodiscard]] auto dense_size(const int_t n) { return static_cast<std::size_t>(n) * static_cast<std::size_t>(n); }

    [[nodiscard]] auto make_diagonal(const int_t n, const double value = 1.) {
        std::vector<double> a(dense_size(n), 0.);
        for(int_t i = 0; i < n; ++i) a[static_cast<std::size_t>(i) * static_cast<std::size_t>(n) + static_cast<std::size_t>(i)] = value + static_cast<double>(i);
        return a;
    }

    [[nodiscard]] auto make_tridiagonal(const int_t n, const double diag, const double lower, const double upper) {
        std::vector<double> a(dense_size(n), 0.);
        for(int_t i = 0; i < n; ++i) {
            const auto row = static_cast<std::size_t>(i) * static_cast<std::size_t>(n);
            if(i > 0) a[row + static_cast<std::size_t>(i - 1)] = lower;
            a[row + static_cast<std::size_t>(i)] = diag;
            if(i + 1 < n) a[row + static_cast<std::size_t>(i + 1)] = upper;
        }
        return a;
    }

    [[nodiscard]] auto dense_to_csr(const std::vector<double>& a, const int_t n) {
        csr_data mat;
        mat.n = n;
        mat.local_n = n;
        mat.row_ptr.resize(static_cast<std::size_t>(n) + 1);

        for(int_t i = 0; i < n; ++i) {
            mat.row_ptr[static_cast<std::size_t>(i)] = mat.nnz();
            const auto row = static_cast<std::size_t>(i) * static_cast<std::size_t>(n);
            for(int_t j = 0; j < n; ++j)
                if(0. != a[row + static_cast<std::size_t>(j)]) {
                    mat.col_idx.push_back(j);
                    mat.data.push_back(a[row + static_cast<std::size_t>(j)]);
                }
        }
        mat.row_ptr[static_cast<std::size_t>(n)] = mat.nnz();

        return mat;
    }

    [[nodiscard]] auto dense_to_csr_block(const std::vector<double>& a, const int_t n, const int_t begin, const int_t local_n) {
        csr_data mat;
        mat.n = n;
        mat.local_n = local_n;
        mat.row_ptr.resize(static_cast<std::size_t>(local_n) + 1);

        for(int_t i = 0; i < local_n; ++i) {
            mat.row_ptr[static_cast<std::size_t>(i)] = mat.nnz();
            const auto row = static_cast<std::size_t>(begin + i) * static_cast<std::size_t>(n);
            for(int_t j = 0; j < n; ++j)
                if(0. != a[row + static_cast<std::size_t>(j)]) {
                    mat.col_idx.push_back(j);
                    mat.data.push_back(a[row + static_cast<std::size_t>(j)]);
                }
        }
        mat.row_ptr[static_cast<std::size_t>(local_n)] = mat.nnz();

        return mat;
    }

    [[nodiscard]] auto to_column_major(const std::vector<double>& a, const int_t n) {
        std::vector<double> out(a.size());
        for(int_t i = 0; i < n; ++i)
            for(int_t j = 0; j < n; ++j) out[static_cast<std::size_t>(i) + static_cast<std::size_t>(j) * static_cast<std::size_t>(n)] = a[static_cast<std::size_t>(i) * static_cast<std::size_t>(n) + static_cast<std::size_t>(j)];
        return out;
    }

    [[nodiscard]] auto multiply(const std::vector<double>& a, const std::vector<double>& x, const int_t n, const int_t nrhs) {
        std::vector<double> b(static_cast<std::size_t>(n) * static_cast<std::size_t>(nrhs), 0.);
        for(int_t k = 0; k < nrhs; ++k)
            for(int_t i = 0; i < n; ++i) {
                auto sum = 0.;
                for(int_t j = 0; j < n; ++j) sum += a[static_cast<std::size_t>(i) * static_cast<std::size_t>(n) + static_cast<std::size_t>(j)] * x[static_cast<std::size_t>(j) + static_cast<std::size_t>(k) * static_cast<std::size_t>(n)];
                b[static_cast<std::size_t>(i) + static_cast<std::size_t>(k) * static_cast<std::size_t>(n)] = sum;
            }
        return b;
    }

    [[nodiscard]] auto ones_solution(const int_t n, const int_t nrhs) {
        return std::vector<double>(static_cast<std::size_t>(n) * static_cast<std::size_t>(nrhs), 1.);
    }

    void check_solution(const std::vector<double>& a, const int_t n, const int_t nrhs, const std::vector<double>& b, const std::vector<double>& x_true, const std::vector<double>& x, const double tol) {
        REQUIRE(x.size() == x_true.size());
        REQUIRE(x.size() == b.size());

        const auto a_col = to_column_major(a, n);
        const auto residual = ezp::test::full_residual<double>(a_col, x, b, n, nrhs);
        REQUIRE(residual < tol);

        auto error = 0.;
        for(std::size_t i = 0; i < x.size(); ++i) error = std::max(error, std::abs(x[i] - x_true[i]));
        REQUIRE(error < tol);
    }

    [[nodiscard]] auto solve_centralized(lis& solver, const csr_data& mat, const std::vector<double>& rhs, const int_t nrhs) {
        const auto rank = mpl::environment::comm_world().rank();

        // The wrapper only reads the input matrix; it copies the CSR storage
        // before handing it to LIS. The public CSR type nevertheless exposes
        // non-const pointers, so the const view is cast away here.
        auto* row_ptr = const_cast<int_t*>(mat.row_ptr.data());
        auto* col_idx = const_cast<int_t*>(mat.col_idx.data());
        auto* data = const_cast<double*>(mat.data.data());

        solve_result result;
        if(0 == rank) result.solution = rhs;

        result.info = solver.solve({mat.n, mat.nnz(), 0 == rank ? row_ptr : nullptr, 0 == rank ? col_idx : nullptr, 0 == rank ? data : nullptr}, {mat.n, nrhs, 0 == rank ? result.solution.data() : nullptr});

        return result;
    }

    [[nodiscard]] auto solve_rhs(lis& solver, const int_t n, const std::vector<double>& rhs, const int_t nrhs) {
        const auto rank = mpl::environment::comm_world().rank();

        solve_result result;
        if(0 == rank) result.solution = rhs;

        result.info = solver.solve({n, nrhs, 0 == rank ? result.solution.data() : nullptr});

        return result;
    }

    [[nodiscard]] auto solve_distributed(lis& solver, const csr_data& block, const std::vector<double>& rhs, const int_t nrhs) {
        const auto rank = mpl::environment::comm_world().rank();

        auto* row_ptr = const_cast<int_t*>(block.row_ptr.data());
        auto* col_idx = const_cast<int_t*>(block.col_idx.data());
        auto* data = const_cast<double*>(block.data.data());

        solve_result result;
        if(0 == rank) result.solution = rhs;

        result.info = solver.solve({block.n, block.local_n, block.nnz(), row_ptr, col_idx, data}, {block.n, nrhs, 0 == rank ? result.solution.data() : nullptr});

        return result;
    }

    void check_root(const solve_result& result, const std::vector<double>& a, const int_t n, const int_t nrhs, const std::vector<double>& b, const std::vector<double>& x_true, const double tol) {
        if(0 != mpl::environment::comm_world().rank()) return;

        REQUIRE(result.info == LIS_SUCCESS);
        check_solution(a, n, nrhs, b, x_true, result.solution, tol);
    }

    struct block_range {
        int_t begin{0};
        int_t local_n{0};
    };

    [[nodiscard]] auto distribute(const int_t n, const int_t size, const int_t rank) {
        const auto base = n / size;
        const auto remainder = n % size;
        return block_range{rank * base + std::min(rank, remainder), base + (rank < remainder ? 1 : 0)};
    }

    [[nodiscard]] auto make_random_spd(std::mt19937& gen, const int_t n) {
        std::vector<double> a(dense_size(n), 0.);
        std::uniform_real_distribution<double> value(-1., 1.);
        std::uniform_int_distribution<int_t> row_dist(0, n - 1);
        std::uniform_int_distribution<int_t> count_dist(0, 3);

        for(int_t i = 0; i < n; ++i) {
            const auto count = count_dist(gen);
            for(int_t k = 0; k < count; ++k) {
                const auto j = row_dist(gen);
                if(j == i) continue;
                const auto v = value(gen);
                a[static_cast<std::size_t>(i) * static_cast<std::size_t>(n) + static_cast<std::size_t>(j)] += v;
                a[static_cast<std::size_t>(j) * static_cast<std::size_t>(n) + static_cast<std::size_t>(i)] += v;
            }
        }

        for(int_t i = 0; i < n; ++i) {
            auto off_diagonal = 0.;
            for(int_t j = 0; j < n; ++j)
                if(j != i) off_diagonal += std::abs(a[static_cast<std::size_t>(i) * static_cast<std::size_t>(n) + static_cast<std::size_t>(j)]);
            a[static_cast<std::size_t>(i) * static_cast<std::size_t>(n) + static_cast<std::size_t>(i)] = 1. + off_diagonal;
        }

        return a;
    }

    [[nodiscard]] auto make_random_nonsymmetric(std::mt19937& gen, const int_t n) {
        std::vector<double> a(dense_size(n), 0.);
        std::uniform_real_distribution<double> value(-1., 1.);
        std::uniform_int_distribution<int_t> row_dist(0, n - 1);
        std::uniform_int_distribution<int_t> count_dist(0, 3);

        for(int_t i = 0; i < n; ++i) {
            const auto count = count_dist(gen);
            for(int_t k = 0; k < count; ++k) {
                const auto j = row_dist(gen);
                if(j == i) continue;
                a[static_cast<std::size_t>(i) * static_cast<std::size_t>(n) + static_cast<std::size_t>(j)] += value(gen);
            }
        }

        for(int_t i = 0; i < n; ++i) {
            auto off_diagonal = 0.;
            for(int_t j = 0; j < n; ++j)
                if(j != i) off_diagonal += std::abs(a[static_cast<std::size_t>(i) * static_cast<std::size_t>(n) + static_cast<std::size_t>(j)]);
            a[static_cast<std::size_t>(i) * static_cast<std::size_t>(n) + static_cast<std::size_t>(i)] = 1. + off_diagonal;
        }

        return a;
    }

    [[nodiscard]] auto make_random_solution(std::mt19937& gen, const int_t n, const int_t nrhs) {
        std::vector<double> x(static_cast<std::size_t>(n) * static_cast<std::size_t>(nrhs));
        std::uniform_real_distribution<double> value(-1., 1.);
        for(auto& entry : x) entry = value(gen);
        return x;
    }

    void centralized_smallest() {
        const auto& comm_world{mpl::environment::comm_world()};
        const auto n = static_cast<int_t>(comm_world.size());

        const auto a = make_diagonal(n);
        const auto mat = dense_to_csr(a, n);
        const auto x_true = ones_solution(n, 1);
        const auto b = multiply(a, x_true, n, 1);

        auto solver = lis("-print 0");
        const auto result = solve_centralized(solver, mat, b, 1);

        check_root(result, a, n, 1, b, x_true, LIS_TOL);
    }

    void centralized_diagonal() {
        const auto& comm_world{mpl::environment::comm_world()};
        const auto n = std::max<int_t>(10, 2 * static_cast<int_t>(comm_world.size()));

        const auto a = make_diagonal(n);
        const auto mat = dense_to_csr(a, n);
        const auto x_true = ones_solution(n, 1);
        const auto b = multiply(a, x_true, n, 1);

        auto solver = lis("-i cg -p jacobi -print 0 -tol 1e-14");
        const auto result = solve_centralized(solver, mat, b, 1);

        check_root(result, a, n, 1, b, x_true, LIS_TOL);
    }

    void centralized_diagonal_multi_rhs() {
        const auto& comm_world{mpl::environment::comm_world()};
        const auto n = std::max<int_t>(10, 2 * static_cast<int_t>(comm_world.size()));
        constexpr int_t nrhs = 4;

        const auto a = make_diagonal(n);
        const auto mat = dense_to_csr(a, n);

        std::vector<double> x_true(static_cast<std::size_t>(n) * static_cast<std::size_t>(nrhs));
        for(int_t k = 0; k < nrhs; ++k)
            for(int_t i = 0; i < n; ++i) x_true[static_cast<std::size_t>(i) + static_cast<std::size_t>(k) * static_cast<std::size_t>(n)] = static_cast<double>(k + 1);

        const auto b = multiply(a, x_true, n, nrhs);

        auto solver = lis("-i cg -p jacobi -print 0 -tol 1e-14");
        const auto result = solve_centralized(solver, mat, b, nrhs);

        check_root(result, a, n, nrhs, b, x_true, LIS_TOL);
    }

    void centralized_tridiagonal_spd() {
        const auto& comm_world{mpl::environment::comm_world()};
        const auto n = std::max<int_t>(37, 3 * static_cast<int_t>(comm_world.size()));

        const auto a = make_tridiagonal(n, 4., -1., -1.);
        const auto mat = dense_to_csr(a, n);
        const auto x_true = ones_solution(n, 1);
        const auto b = multiply(a, x_true, n, 1);

        auto solver = lis("-i cg -p jacobi -print 0 -tol 1e-14");
        const auto result = solve_centralized(solver, mat, b, 1);

        check_root(result, a, n, 1, b, x_true, LIS_TOL);
    }

    void centralized_tridiagonal_spd_multi_rhs() {
        const auto& comm_world{mpl::environment::comm_world()};
        const auto n = std::max<int_t>(29, 3 * static_cast<int_t>(comm_world.size()));
        constexpr int_t nrhs = 3;

        const auto a = make_tridiagonal(n, 6., -2., -1.);
        const auto mat = dense_to_csr(a, n);

        std::vector<double> x_true(static_cast<std::size_t>(n) * static_cast<std::size_t>(nrhs));
        for(int_t k = 0; k < nrhs; ++k)
            for(int_t i = 0; i < n; ++i) x_true[static_cast<std::size_t>(i) + static_cast<std::size_t>(k) * static_cast<std::size_t>(n)] = 1. + .25 * static_cast<double>(k);

        const auto b = multiply(a, x_true, n, nrhs);

        auto solver = lis("-i cg -p ssor -print 0 -tol 1e-14");
        const auto result = solve_centralized(solver, mat, b, nrhs);

        check_root(result, a, n, nrhs, b, x_true, LIS_TOL);
    }

    void centralized_tridiagonal_nonsymmetric() {
        const auto& comm_world{mpl::environment::comm_world()};
        const auto n = std::max<int_t>(31, 3 * static_cast<int_t>(comm_world.size()));
        constexpr int_t nrhs = 2;

        const auto a = make_tridiagonal(n, 5., -2., -1.);
        const auto mat = dense_to_csr(a, n);

        std::vector<double> x_true(static_cast<std::size_t>(n) * static_cast<std::size_t>(nrhs));
        for(int_t k = 0; k < nrhs; ++k)
            for(int_t i = 0; i < n; ++i) x_true[static_cast<std::size_t>(i) + static_cast<std::size_t>(k) * static_cast<std::size_t>(n)] = 1. - .5 * static_cast<double>(k);

        const auto b = multiply(a, x_true, n, nrhs);

        auto solver = lis("-i gmres -p ilu -ilu_fill 1 -restart 40 -print 0 -tol 1e-14");
        const auto result = solve_centralized(solver, mat, b, nrhs);

        check_root(result, a, n, nrhs, b, x_true, LIS_TOL);
    }

    void centralized_options() {
        const auto& comm_world{mpl::environment::comm_world()};
        const auto n = std::max<int_t>(31, 2 * static_cast<int_t>(comm_world.size()));
        constexpr int_t nrhs = 2;

        const auto a = make_tridiagonal(n, 4., -1., -1.);
        const auto mat = dense_to_csr(a, n);
        const auto x_true = ones_solution(n, nrhs);
        const auto b = multiply(a, x_true, n, nrhs);

        const std::string options[]{
            "-i cg -p jacobi",
            "-i cg -p ssor",
            "-i bicg -p jacobi",
            "-i bicgstab -p ilu -ilu_fill 1",
            "-i bicgstabl -p ilu -ilu_fill 1 -ell 2",
            "-i cgs -p ilu -ilu_fill 1",
            "-i gmres -p none -restart 40",
            "-i gmres -p ilu -ilu_fill 1 -restart 40",
            "-i fgmres -p ilu -ilu_fill 1",
            "-i minres -p none",
            "-i tfqmr -p jacobi",
            "-i gpbicg -p ilu -ilu_fill 1",
            "-i cr -p none",
            "-i idrs -p ilu -ilu_fill 1",
            ""
        };

        for(const auto& option : options) {
            TEST_CAPTURE(option);
            auto solver = lis(option + " -print 0 -tol 1e-14 -maxiter 5000");
            const auto result = solve_centralized(solver, mat, b, nrhs);

            check_root(result, a, n, nrhs, b, x_true, LIS_TOL);
        }
    }

    void centralized_nonsymmetric_options() {
        const auto& comm_world{mpl::environment::comm_world()};
        const auto n = std::max<int_t>(31, 2 * static_cast<int_t>(comm_world.size()));
        constexpr int_t nrhs = 2;

        const auto a = make_tridiagonal(n, 5., -2., -1.);
        const auto mat = dense_to_csr(a, n);
        const auto x_true = ones_solution(n, nrhs);
        const auto b = multiply(a, x_true, n, nrhs);

        const std::string options[]{
            "-i gmres -p ilu -ilu_fill 1 -restart 40",
            "-i fgmres -p ilu -ilu_fill 1",
            "-i bicgstab -p ilu -ilu_fill 1",
            "-i bicg -p jacobi",
            "-i cgs -p ilu -ilu_fill 1",
            "-i tfqmr -p jacobi",
            "-i gpbicg -p ilu -ilu_fill 1"
        };

        for(const auto& option : options) {
            TEST_CAPTURE(option);
            auto solver = lis(option + " -print 0 -tol 1e-14 -maxiter 5000");
            const auto result = solve_centralized(solver, mat, b, nrhs);

            check_root(result, a, n, nrhs, b, x_true, LIS_TOL);
        }
    }

    void centralized_set_option_and_reuse() {
        const auto& comm_world{mpl::environment::comm_world()};
        const auto size = static_cast<int_t>(comm_world.size());

        auto solver = lis("-i cg -p jacobi -print 0 -tol 1e-14");

        for(const auto n : {std::max<int_t>(10, 2 * size), std::max<int_t>(25, 3 * size), std::max<int_t>(40, 4 * size)}) {
            const auto a = make_tridiagonal(n, 4., -1., -1.);
            const auto mat = dense_to_csr(a, n);
            const auto x_true = ones_solution(n, 1);
            const auto b = multiply(a, x_true, n, 1);

            const auto first = solve_centralized(solver, mat, b, 1);
            check_root(first, a, n, 1, b, x_true, LIS_TOL);

            // The matrix must remain available for the right-hand-side-only overload.
            const auto second = solve_rhs(solver, n, b, 1);
            check_root(second, a, n, 1, b, x_true, LIS_TOL);
        }

        solver.set_option("-i gmres -p ilu -ilu_fill 1 -restart 40 -print 0 -tol 1e-14");

        const auto n = std::max<int_t>(33, 3 * size);
        const auto a = make_tridiagonal(n, 5., -2., -1.);
        const auto mat = dense_to_csr(a, n);
        const auto x_true = ones_solution(n, 2);
        const auto b = multiply(a, x_true, n, 2);

        const auto result = solve_centralized(solver, mat, b, 2);
        check_root(result, a, n, 2, b, x_true, LIS_TOL);
    }

    void centralized_zero_rhs() {
        const auto& comm_world{mpl::environment::comm_world()};
        const auto n = std::max<int_t>(10, 2 * static_cast<int_t>(comm_world.size()));

        const auto a = make_tridiagonal(n, 4., -1., -1.);
        const auto mat = dense_to_csr(a, n);
        const auto b = std::vector<double>(static_cast<std::size_t>(n), 0.);

        auto solver = lis("-print 0");
        const auto result = solve_centralized(solver, mat, b, 1);

        if(0 == comm_world.rank()) {
            REQUIRE(result.info == LIS_SUCCESS);
            for(const auto value : result.solution) REQUIRE(std::abs(value) < LIS_TOL);
        }
    }

    void centralized_zero_rhs_columns() {
        const auto& comm_world{mpl::environment::comm_world()};
        const auto n = std::max<int_t>(10, 2 * static_cast<int_t>(comm_world.size()));

        const auto mat = dense_to_csr(make_tridiagonal(n, 4., -1., -1.), n);

        auto solver = lis("-print 0");
        const auto result = solve_centralized(solver, mat, {}, 0);

        if(0 == comm_world.rank()) REQUIRE(result.info == LIS_SUCCESS);
    }

    void centralized_random_spd() {
        const auto& comm_world{mpl::environment::comm_world()};
        const auto size = static_cast<int_t>(comm_world.size());

        for(auto k = 0; k < REPEAT; ++k) {
            std::mt19937 gen(static_cast<std::mt19937::result_type>(1000 + k));

            const auto n = std::max(std::uniform_int_distribution<int_t>(2, 80)(gen), size);
            const auto nrhs = std::uniform_int_distribution<int_t>(1, 5)(gen);

            const auto a = make_random_spd(gen, n);
            const auto x_true = make_random_solution(gen, n, nrhs);
            const auto b = multiply(a, x_true, n, nrhs);
            const auto mat = dense_to_csr(a, n);

            auto solver = lis("-i cg -p jacobi -print 0 -tol 1e-14 -maxiter 5000");
            const auto result = solve_centralized(solver, mat, b, nrhs);

            check_root(result, a, n, nrhs, b, x_true, LIS_RANDOM_TOL);
        }
    }

    void centralized_random_nonsymmetric() {
        const auto& comm_world{mpl::environment::comm_world()};
        const auto size = static_cast<int_t>(comm_world.size());

        for(auto k = 0; k < REPEAT; ++k) {
            std::mt19937 gen(static_cast<std::mt19937::result_type>(2000 + k));

            const auto n = std::max(std::uniform_int_distribution<int_t>(2, 80)(gen), size);
            const auto nrhs = std::uniform_int_distribution<int_t>(1, 5)(gen);

            const auto a = make_random_nonsymmetric(gen, n);
            const auto x_true = make_random_solution(gen, n, nrhs);
            const auto b = multiply(a, x_true, n, nrhs);
            const auto mat = dense_to_csr(a, n);

            auto solver = lis("-i gmres -p ilu -ilu_fill 1 -restart 50 -print 0 -tol 1e-14 -maxiter 5000");
            const auto result = solve_centralized(solver, mat, b, nrhs);

            check_root(result, a, n, nrhs, b, x_true, LIS_RANDOM_TOL);
        }
    }

    void distributed_tridiagonal_spd() {
        const auto& comm_world{mpl::environment::comm_world()};
        const auto rank = static_cast<int_t>(comm_world.rank());
        const auto size = static_cast<int_t>(comm_world.size());

        const auto n = std::max<int_t>(24, 4 * size);
        const auto range = distribute(n, size, rank);

        const auto a = make_tridiagonal(n, 4., -1., -1.);
        const auto block = dense_to_csr_block(a, n, range.begin, range.local_n);
        const auto x_true = ones_solution(n, 2);
        const auto b = multiply(a, x_true, n, 2);

        auto solver = lis("-i cg -p jacobi -print 0 -tol 1e-14");
        const auto first = solve_distributed(solver, block, b, 2);
        check_root(first, a, n, 2, b, x_true, LIS_TOL);

        // The distributed matrix must remain usable for further right-hand sides.
        const auto second = solve_rhs(solver, n, b, 2);
        check_root(second, a, n, 2, b, x_true, LIS_TOL);
    }

    void distributed_tridiagonal_nonsymmetric() {
        const auto& comm_world{mpl::environment::comm_world()};
        const auto rank = static_cast<int_t>(comm_world.rank());
        const auto size = static_cast<int_t>(comm_world.size());

        const auto n = std::max<int_t>(20, 3 * size);
        const auto range = distribute(n, size, rank);

        const auto a = make_tridiagonal(n, 5., -2., -1.);
        const auto block = dense_to_csr_block(a, n, range.begin, range.local_n);
        const auto x_true = ones_solution(n, 1);
        const auto b = multiply(a, x_true, n, 1);

        auto solver = lis("-i gmres -p ilu -ilu_fill 1 -restart 40 -print 0 -tol 1e-14");
        const auto result = solve_distributed(solver, block, b, 1);

        check_root(result, a, n, 1, b, x_true, LIS_TOL);
    }

    void distributed_multiple_rhs() {
        const auto& comm_world{mpl::environment::comm_world()};
        const auto rank = static_cast<int_t>(comm_world.rank());
        const auto size = static_cast<int_t>(comm_world.size());

        const auto n = std::max<int_t>(16, 2 * size);
        constexpr int_t nrhs = 5;
        const auto range = distribute(n, size, rank);

        const auto a = make_tridiagonal(n, 6., -2., -1.);
        const auto block = dense_to_csr_block(a, n, range.begin, range.local_n);

        std::vector<double> x_true(static_cast<std::size_t>(n) * static_cast<std::size_t>(nrhs));
        for(int_t k = 0; k < nrhs; ++k)
            for(int_t i = 0; i < n; ++i) x_true[static_cast<std::size_t>(i) + static_cast<std::size_t>(k) * static_cast<std::size_t>(n)] = 1. + .125 * static_cast<double>(k);

        const auto b = multiply(a, x_true, n, nrhs);

        auto solver = lis("-i cg -p ssor -print 0 -tol 1e-14");
        const auto result = solve_distributed(solver, block, b, nrhs);

        check_root(result, a, n, nrhs, b, x_true, LIS_TOL);
    }

    void distributed_random_spd() {
        const auto& comm_world{mpl::environment::comm_world()};
        const auto rank = static_cast<int_t>(comm_world.rank());
        const auto size = static_cast<int_t>(comm_world.size());

        for(auto k = 0; k < REPEAT; ++k) {
            std::mt19937 gen(static_cast<std::mt19937::result_type>(3000 + k));

            const auto n = std::max(std::uniform_int_distribution<int_t>(2, 80)(gen), size);
            const auto nrhs = std::uniform_int_distribution<int_t>(1, 4)(gen);

            const auto a = make_random_spd(gen, n);
            const auto x_true = make_random_solution(gen, n, nrhs);
            const auto b = multiply(a, x_true, n, nrhs);

            const auto range = distribute(n, size, rank);
            const auto block = dense_to_csr_block(a, n, range.begin, range.local_n);

            auto solver = lis("-i cg -p jacobi -print 0 -tol 1e-14 -maxiter 5000");
            const auto result = solve_distributed(solver, block, b, nrhs);

            check_root(result, a, n, nrhs, b, x_true, LIS_RANDOM_TOL);
        }
    }

    void distributed_random_nonsymmetric() {
        const auto& comm_world{mpl::environment::comm_world()};
        const auto rank = static_cast<int_t>(comm_world.rank());
        const auto size = static_cast<int_t>(comm_world.size());

        for(auto k = 0; k < REPEAT; ++k) {
            std::mt19937 gen(static_cast<std::mt19937::result_type>(4000 + k));

            const auto n = std::max(std::uniform_int_distribution<int_t>(2, 80)(gen), size);
            const auto nrhs = std::uniform_int_distribution<int_t>(1, 4)(gen);

            const auto a = make_random_nonsymmetric(gen, n);
            const auto x_true = make_random_solution(gen, n, nrhs);
            const auto b = multiply(a, x_true, n, nrhs);

            const auto range = distribute(n, size, rank);
            const auto block = dense_to_csr_block(a, n, range.begin, range.local_n);

            auto solver = lis("-i gmres -p ilu -ilu_fill 1 -restart 50 -print 0 -tol 1e-14 -maxiter 5000");
            const auto result = solve_distributed(solver, block, b, nrhs);

            check_root(result, a, n, nrhs, b, x_true, LIS_RANDOM_TOL);
        }
    }

    void error_centralized_matrix() {
        const auto& comm_world{mpl::environment::comm_world()};
        const auto rank = static_cast<int_t>(comm_world.rank());
        const auto size = static_cast<int_t>(comm_world.size());
        const auto n = std::max<int_t>(12, 2 * size);

        auto base = dense_to_csr(make_tridiagonal(n, 4., -1., -1.), n);
        const auto b = multiply(make_tridiagonal(n, 4., -1., -1.), ones_solution(n, 1), n, 1);

        const auto check = [&](const int_t nnz, int_t* row_ptr, int_t* col_idx, double* data) {
            auto solver = lis("-print 0");
            const auto info = solver.solve({n, nnz, 0 == rank ? row_ptr : nullptr, 0 == rank ? col_idx : nullptr, 0 == rank ? data : nullptr}, {n, 1, 0 == rank ? const_cast<double*>(b.data()) : nullptr});

            if(0 == rank) REQUIRE(info == LIS_ERR_ILL_ARG);
        };

        // Row pointers must start at zero.
        auto row_ptr = base.row_ptr;
        row_ptr[0] = 1;
        check(base.nnz(), row_ptr.data(), base.col_idx.data(), base.data.data());

        // Row pointers must be non-decreasing.
        row_ptr = base.row_ptr;
        row_ptr[1] = row_ptr[2] + 1;
        check(base.nnz(), row_ptr.data(), base.col_idx.data(), base.data.data());

        // The final row pointer must match nnz.
        row_ptr = base.row_ptr;
        row_ptr[static_cast<std::size_t>(n)] = base.nnz() - 1;
        check(base.nnz(), row_ptr.data(), base.col_idx.data(), base.data.data());

        // A negative nnz is invalid.
        check(-1, base.row_ptr.data(), base.col_idx.data(), base.data.data());

        // Required arrays must be present.
        check(base.nnz(), nullptr, base.col_idx.data(), base.data.data());
        check(base.nnz(), base.row_ptr.data(), nullptr, base.data.data());
        check(base.nnz(), base.row_ptr.data(), base.col_idx.data(), nullptr);

        // Column indices must lie in [0, n).
        auto col_idx = base.col_idx;
        col_idx[static_cast<std::size_t>(n - 1)] = n;
        check(base.nnz(), base.row_ptr.data(), col_idx.data(), base.data.data());

        col_idx = base.col_idx;
        col_idx[0] = -1;
        check(base.nnz(), base.row_ptr.data(), col_idx.data(), base.data.data());

        // A zero-sized system is rejected before any storage is inspected.
        auto solver = lis("-print 0");
        const auto info = solver.solve({0, 0, nullptr, nullptr, nullptr}, {0, 1, nullptr});
        if(0 == rank) REQUIRE(info == LIS_ERR_ILL_ARG);
    }

    void error_distributed_matrix() {
        const auto& comm_world{mpl::environment::comm_world()};
        const auto rank = static_cast<int_t>(comm_world.rank());
        const auto size = static_cast<int_t>(comm_world.size());

        const auto check = [&](const int_t n, const int_t local_n, const int_t nnz, int_t* row_ptr, int_t* col_idx, double* data) {
            std::vector<double> b;
            if(0 == rank) b.assign(static_cast<std::size_t>(std::max<int_t>(n, 0)), 1.);

            auto solver = lis("-print 0");
            const auto info = solver.solve({n, local_n, nnz, row_ptr, col_idx, data}, {n, 1, 0 == rank ? b.data() : nullptr});

            if(0 == rank) REQUIRE(info == LIS_ERR_ILL_ARG);
        };

        // The local row counts must add up to the global size.
        {
            std::vector<int_t> row_ptr{0, 1}, col_idx{0};
            std::vector<double> data{1.};
            check(size + 7, 1, 1, row_ptr.data(), col_idx.data(), data.data());
        }

        // The local row pointer end must match the local nnz.
        {
            std::vector<int_t> row_ptr{0, 0}, col_idx{0};
            std::vector<double> data{1.};
            check(size, 1, 1, row_ptr.data(), col_idx.data(), data.data());
        }

        // A negative nnz is invalid.
        {
            std::vector<int_t> row_ptr{0, 0}, col_idx{0};
            std::vector<double> data{1.};
            check(size, 1, -1, row_ptr.data(), col_idx.data(), data.data());
        }

        // Required local arrays must be present.
        {
            std::vector<int_t> row_ptr{0, 1}, col_idx{0};
            std::vector<double> data{1.};
            check(size, 1, 1, nullptr, col_idx.data(), data.data());
            check(size, 1, 1, row_ptr.data(), nullptr, data.data());
            check(size, 1, 1, row_ptr.data(), col_idx.data(), nullptr);
        }

        // Column indices use global numbering and must lie in [0, n).
        {
            std::vector<int_t> row_ptr{0, 1}, col_idx{size};
            std::vector<double> data{1.};
            check(size, 1, 1, row_ptr.data(), col_idx.data(), data.data());

            col_idx[0] = -1;
            check(size, 1, 1, row_ptr.data(), col_idx.data(), data.data());
        }

        // The local row pointers must start at zero.
        {
            std::vector<int_t> row_ptr{1, 1}, col_idx{0};
            std::vector<double> data{1.};
            check(size, 1, 1, row_ptr.data(), col_idx.data(), data.data());
        }

        // The local row pointers must be non-decreasing.
        {
            std::vector<int_t> row_ptr{0, 2, 1}, col_idx{0};
            std::vector<double> data{1.};
            check(2 * size, 2, 1, row_ptr.data(), col_idx.data(), data.data());
        }
    }

    void error_rhs() {
        const auto& comm_world{mpl::environment::comm_world()};
        const auto rank = static_cast<int_t>(comm_world.rank());
        const auto size = static_cast<int_t>(comm_world.size());
        const auto n = std::max<int_t>(12, 2 * size);

        const auto a = make_tridiagonal(n, 4., -1., -1.);
        auto mat = dense_to_csr(a, n);
        const auto b = multiply(a, ones_solution(n, 1), n, 1);

        const auto check = [&](const int_t n_rows, const int_t nrhs, double* rhs) {
            auto solver = lis("-print 0");
            const auto info = solver.solve({mat.n, mat.nnz(), 0 == rank ? mat.row_ptr.data() : nullptr, 0 == rank ? mat.col_idx.data() : nullptr, 0 == rank ? mat.data.data() : nullptr}, {n_rows, nrhs, 0 == rank ? rhs : nullptr});

            if(0 == rank) REQUIRE(info == LIS_ERR_ILL_ARG);
        };

        // The right-hand side must have one row per matrix row.
        check(n - 1, 1, const_cast<double*>(b.data()));

        // A negative number of right-hand sides is invalid.
        check(n, -1, nullptr);

        // The root process must provide the right-hand side storage.
        check(n, 1, nullptr);

        if(size > 1) {
            // Every process must agree on the number of right-hand sides.
            auto solver = lis("-print 0");
            const auto nrhs = 0 == rank ? int_t{1} : int_t{2};
            const auto info = solver.solve({mat.n, mat.nnz(), 0 == rank ? mat.row_ptr.data() : nullptr, 0 == rank ? mat.col_idx.data() : nullptr, 0 == rank ? mat.data.data() : nullptr}, {n, nrhs, 0 == rank ? const_cast<double*>(b.data()) : nullptr});

            if(0 == rank) REQUIRE(info == LIS_ERR_ILL_ARG);
        }
    }

    void error_rank_and_size() {
        const auto& comm_world{mpl::environment::comm_world()};
        const auto rank = static_cast<int_t>(comm_world.rank());
        const auto size = static_cast<int_t>(comm_world.size());

        // LIS requires at least one row per process.
        {
            const auto n = size - 1;
            auto solver = lis("-print 0");
            const auto info = solver.solve({n, 0, nullptr, nullptr, nullptr}, {n, 1, nullptr});
            if(0 == rank) REQUIRE(info == LIS_ERR_ILL_ARG);
        }

        // All processes must describe the same global system.
        if(size > 1) {
            const auto n = 0 == rank ? int_t{12} : int_t{11};
            auto solver = lis("-print 0");
            const auto info = solver.solve({n, 0, nullptr, nullptr, nullptr}, {n, 1, nullptr});
            if(0 == rank) REQUIRE(info == LIS_ERR_ILL_ARG);
        }

        // Zero and negative sizes are rejected.
        {
            auto solver = lis("-print 0");
            const auto info = solver.solve({0, 0, nullptr, nullptr, nullptr}, {0, 1, nullptr});
            if(0 == rank) REQUIRE(info == LIS_ERR_ILL_ARG);
        }
        {
            auto solver = lis("-print 0");
            const auto info = solver.solve({-1, 0, nullptr, nullptr, nullptr}, {-1, 1, nullptr});
            if(0 == rank) REQUIRE(info == LIS_ERR_ILL_ARG);
        }
    }

    void error_solve_without_matrix() {
        const auto& comm_world{mpl::environment::comm_world()};
        const auto rank = static_cast<int_t>(comm_world.rank());
        const auto size = static_cast<int_t>(comm_world.size());
        const auto n = std::max<int_t>(12, 2 * size);

        std::vector<double> b;
        if(0 == rank) b.assign(static_cast<std::size_t>(n), 1.);

        auto solver = lis("-print 0");
        const auto info = solver.solve({n, 1, 0 == rank ? b.data() : nullptr});

        if(0 == rank) REQUIRE(info == LIS_ERR_ILL_ARG);
    }

#ifdef EZP_ENABLE_TEST
    TEST_CASE("LIS smallest centralized system", "[Sparse Solver][lis]") { centralized_smallest(); }
#else
    void case_centralized_smallest() { centralized_smallest(); }
#endif

#ifdef EZP_ENABLE_TEST
    TEST_CASE("LIS diagonal centralized", "[Sparse Solver][lis]") { centralized_diagonal(); }
#else
    void case_centralized_diagonal() { centralized_diagonal(); }
#endif

#ifdef EZP_ENABLE_TEST
    TEST_CASE("LIS diagonal multiple right-hand sides", "[Sparse Solver][lis]") { centralized_diagonal_multi_rhs(); }
#else
    void case_centralized_diagonal_multi_rhs() { centralized_diagonal_multi_rhs(); }
#endif

#ifdef EZP_ENABLE_TEST
    TEST_CASE("LIS SPD tridiagonal centralized", "[Sparse Solver][lis]") { centralized_tridiagonal_spd(); }
#else
    void case_centralized_tridiagonal_spd() { centralized_tridiagonal_spd(); }
#endif

#ifdef EZP_ENABLE_TEST
    TEST_CASE("LIS SPD tridiagonal multiple right-hand sides", "[Sparse Solver][lis]") { centralized_tridiagonal_spd_multi_rhs(); }
#else
    void case_centralized_tridiagonal_spd_multi_rhs() { centralized_tridiagonal_spd_multi_rhs(); }
#endif

#ifdef EZP_ENABLE_TEST
    TEST_CASE("LIS nonsymmetric tridiagonal centralized", "[Sparse Solver][lis]") { centralized_tridiagonal_nonsymmetric(); }
#else
    void case_centralized_tridiagonal_nonsymmetric() { centralized_tridiagonal_nonsymmetric(); }
#endif

#ifdef EZP_ENABLE_TEST
    TEST_CASE("LIS solver and preconditioner options", "[Sparse Solver][lis]") { centralized_options(); }
#else
    void case_centralized_options() { centralized_options(); }
#endif

#ifdef EZP_ENABLE_TEST
    TEST_CASE("LIS nonsymmetric solver options", "[Sparse Solver][lis]") { centralized_nonsymmetric_options(); }
#else
    void case_centralized_nonsymmetric_options() { centralized_nonsymmetric_options(); }
#endif

#ifdef EZP_ENABLE_TEST
    TEST_CASE("LIS set_option and solver reuse", "[Sparse Solver][lis]") { centralized_set_option_and_reuse(); }
#else
    void case_centralized_set_option_and_reuse() { centralized_set_option_and_reuse(); }
#endif

#ifdef EZP_ENABLE_TEST
    TEST_CASE("LIS zero right-hand side", "[Sparse Solver][lis]") { centralized_zero_rhs(); }
#else
    void case_centralized_zero_rhs() { centralized_zero_rhs(); }
#endif

#ifdef EZP_ENABLE_TEST
    TEST_CASE("LIS zero right-hand side columns", "[Sparse Solver][lis]") { centralized_zero_rhs_columns(); }
#else
    void case_centralized_zero_rhs_columns() { centralized_zero_rhs_columns(); }
#endif

#ifdef EZP_ENABLE_TEST
    TEST_CASE("LIS random SPD centralized", "[Sparse Solver][lis]") { centralized_random_spd(); }
#else
    void case_centralized_random_spd() { centralized_random_spd(); }
#endif

#ifdef EZP_ENABLE_TEST
    TEST_CASE("LIS random nonsymmetric centralized", "[Sparse Solver][lis]") { centralized_random_nonsymmetric(); }
#else
    void case_centralized_random_nonsymmetric() { centralized_random_nonsymmetric(); }
#endif

#ifdef EZP_ENABLE_TEST
    TEST_CASE("LIS distributed SPD tridiagonal", "[Sparse Solver][lis]") { distributed_tridiagonal_spd(); }
#else
    void case_distributed_tridiagonal_spd() { distributed_tridiagonal_spd(); }
#endif

#ifdef EZP_ENABLE_TEST
    TEST_CASE("LIS distributed nonsymmetric tridiagonal", "[Sparse Solver][lis]") { distributed_tridiagonal_nonsymmetric(); }
#else
    void case_distributed_tridiagonal_nonsymmetric() { distributed_tridiagonal_nonsymmetric(); }
#endif

#ifdef EZP_ENABLE_TEST
    TEST_CASE("LIS distributed multiple right-hand sides", "[Sparse Solver][lis]") { distributed_multiple_rhs(); }
#else
    void case_distributed_multiple_rhs() { distributed_multiple_rhs(); }
#endif

#ifdef EZP_ENABLE_TEST
    TEST_CASE("LIS random SPD distributed", "[Sparse Solver][lis]") { distributed_random_spd(); }
#else
    void case_distributed_random_spd() { distributed_random_spd(); }
#endif

#ifdef EZP_ENABLE_TEST
    TEST_CASE("LIS random nonsymmetric distributed", "[Sparse Solver][lis]") { distributed_random_nonsymmetric(); }
#else
    void case_distributed_random_nonsymmetric() { distributed_random_nonsymmetric(); }
#endif

#ifdef EZP_ENABLE_TEST
    TEST_CASE("LIS rejects invalid centralized matrix", "[Sparse Solver][lis]") { error_centralized_matrix(); }
#else
    void case_error_centralized_matrix() { error_centralized_matrix(); }
#endif

#ifdef EZP_ENABLE_TEST
    TEST_CASE("LIS rejects invalid distributed matrix", "[Sparse Solver][lis]") { error_distributed_matrix(); }
#else
    void case_error_distributed_matrix() { error_distributed_matrix(); }
#endif

#ifdef EZP_ENABLE_TEST
    TEST_CASE("LIS rejects invalid right-hand side", "[Sparse Solver][lis]") { error_rhs(); }
#else
    void case_error_rhs() { error_rhs(); }
#endif

#ifdef EZP_ENABLE_TEST
    TEST_CASE("LIS rejects invalid rank and size", "[Sparse Solver][lis]") { error_rank_and_size(); }
#else
    void case_error_rank_and_size() { error_rank_and_size(); }
#endif

#ifdef EZP_ENABLE_TEST
    TEST_CASE("LIS rejects solve without matrix", "[Sparse Solver][lis]") { error_solve_without_matrix(); }
#else
    void case_error_solve_without_matrix() { error_solve_without_matrix(); }
#endif

} // namespace

#ifndef EZP_ENABLE_TEST
int main(const int argc, const char* argv[]) {
    if(argc <= 1) {
        volatile int i = 0;
        while(0 == i) std::this_thread::sleep_for(seconds(10));
    }
    else REPEAT = static_cast<int>(std::strtol(argv[1], nullptr, 10));

    case_centralized_smallest();
    case_centralized_diagonal();
    case_centralized_diagonal_multi_rhs();
    case_centralized_tridiagonal_spd();
    case_centralized_tridiagonal_spd_multi_rhs();
    case_centralized_tridiagonal_nonsymmetric();
    case_centralized_options();
    case_centralized_nonsymmetric_options();
    case_centralized_set_option_and_reuse();
    case_centralized_zero_rhs();
    case_centralized_zero_rhs_columns();
    case_centralized_random_spd();
    case_centralized_random_nonsymmetric();
    case_distributed_tridiagonal_spd();
    case_distributed_tridiagonal_nonsymmetric();
    case_distributed_multiple_rhs();
    case_distributed_random_spd();
    case_distributed_random_nonsymmetric();
    case_error_centralized_matrix();
    case_error_distributed_matrix();
    case_error_rhs();
    case_error_rank_and_size();
    case_error_solve_without_matrix();

    return 0;
}
#endif
