#include <ezp/mumps.hpp>

#include "benchmark.hpp"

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

auto benchmark_mumps(const int n, const int nnz, std::vector<int>& row, std::vector<int>& col, std::vector<flt_t>& val) {
    std::vector b(n, flt_t{1});
    auto solver = ezp::mumps<double, int>();

    solver.icntl_printing_level(1);

    int info;
    BENCHMARK("MUMPS Full Solve") {
        info = solver.solve({n, nnz, row.data(), col.data(), val.data()}, {n, 1, b.data()});
        REQUIRE(0 == info);
    };
    BENCHMARK("MUMPS Factored Solve") {
        info = solver.solve({n, 1, b.data()});
        REQUIRE(0 == info);
    };
    // BENCHMARK("MUMPS Full Solve Repeat") {
    //     info = solver.solve({n, nnz, row.data(), col.data(), val.data()}, {n, 1, b.data()});
    //     REQUIRE(0 == info);
    // };
    // BENCHMARK("MUMPS Factored Solve Repeat") {
    //     info = solver.solve({n, 1, b.data()});
    //     REQUIRE(0 == info);
    // };

#ifndef EZP_ENABLE_TEST
    if(ezp::get_env<>().rank() == 0) std::cout << "MUMPS Solve Info: " << info << '\n';
#endif
}

TEST_CASE("MUMPS Benchmark", "[Benchmarking]") {
    ezp::blacs_env<>::do_not_manage_mpi();

    try {
        auto [n, nnz, row, col, val] = prepare<false>("../.dirty/DKTS3.mtx");
        benchmark_mumps(n, nnz, row, col, val);
    }
    catch(...) {
    }

#ifndef EZP_ENABLE_TEST
    return 0;
#endif
}
