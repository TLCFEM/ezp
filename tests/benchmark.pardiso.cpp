#include "benchmark.hpp"

#ifdef EZP_MKL

#include <ezp/pardiso.hpp>

#include <type_traits>

#ifndef EZP_ENABLE_TEST
#include <iostream>

#define BENCHMARK(name)
#define TEST_CASE(name, tag) int main(int, char*[])
#define REQUIRE(condition)
#else
#include <catch2/catchy.hpp>
#endif

using namespace ezp;
using namespace ezp::test;

auto benchmark_pardiso(const int n, const int nnz, std::vector<int>& row, std::vector<int>& col, std::vector<flt_t>& val) {
    std::vector b(n, flt_t{1});
    auto solver = ezp::pardiso<flt_t, ezp::int_t>(ezp::real_and_nonsymmetric, ezp::no_output);

    solver.iparm_default_value(1);
    solver.iparm_reducing_ordering(3);
    solver.iparm_iterative_refinement(2);
    solver.iparm_pivoting_perturbation(std::is_same_v<flt_t, double> ? 14 : 7);
    solver.iparm_weighted_matching(1);
    solver.iparm_scaling(1);

    const ezp::sparse_coo_mat coo_mat{n, nnz, row.data(), col.data(), val.data()};

    ezp::int_t info;
    BENCHMARK("PARDISO Full Solve") {
        info = solver.solve(ezp::sparse_csr_mat<flt_t, ezp::int_t>{coo_mat, true, false}, {n, 1, b.data()});
        REQUIRE(0 == info);
    };
    BENCHMARK("PARDISO Factored Solve") {
        info = solver.solve({n, 1, b.data()});
        REQUIRE(0 == info);
    };
    // BENCHMARK("PARDISO Full Solve Repeat") {
    //     info = solver.solve(ezp::sparse_csr_mat<flt_t, ezp::int_t>{coo_mat, true, false}, {n, 1, b.data()});
    //     REQUIRE(0 == info);
    // };
    // BENCHMARK("PARDISO Factored Solve Repeat") {
    //     info = solver.solve({n, 1, b.data()});
    //     REQUIRE(0 == info);
    // };

#ifndef EZP_ENABLE_TEST
    if(ezp::get_env<>().rank() == 0) std::cout << "PARDISO Solve Info: " << info << '\n';
#endif
}

TEST_CASE("PARDISO Benchmark", "[Benchmarking]") {
    ezp::blacs_env<>::do_not_manage_mpi();

    try {
        auto [n, nnz, row, col, val] = prepare<false>("../.dirty/DKTS3.mtx");
        benchmark_pardiso(n, nnz, row, col, val);
    }
    catch(...) {
    }

#ifndef EZP_ENABLE_TEST
    return 0;
#endif
}

#elif !defined(EZP_ENABLE_TEST)
int main() { return 0; }
#endif
