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
/**
 * @brief Example caller to the `pardiso` solver.
 *
 * @author tlc
 * @date 23/03/2025
 * @version 1.0.0
 * @file example.pardiso.cpp
 * @{
 */

#include <ezp/pardiso.hpp>
#include <iomanip>
#include <iostream>

int main() {
#ifdef EZP_MKL
    const auto& comm_world{mpl::environment::comm_world()};

    auto solver = ezp::pardiso<double, ezp::int_t>(ezp::matrix_type::real_and_nonsymmetric, ezp::message_level::no_output);

    ezp::int_t N = 10, NRHS = 1;

    std::vector<ezp::int_t> ia, ja;
    std::vector<double> a, b;

    const auto populate = [&] {
        if(0 != comm_world.rank()) return;

        // initialise one-based CSR matrix on the root process
        ia.resize(N + 1);
        ja.resize(N);
        a.resize(N);
        b.resize(N * NRHS);

        for(auto i = 0; i < N; i++) ia[i] = ja[i] = static_cast<ezp::int_t>(a[i] = i + 1);
        ia[N] = N + 1;

        std::ranges::fill(b, 1.);
    };

    populate();

    // need to wrap the data in sparse_csr_mat objects
    auto info = solver.solve({N, N, ia.data(), ja.data(), a.data()}, {N, NRHS, b.data()});

    const auto print = [&] {
        if(0 != comm_world.rank()) return;

        std::cout << std::fixed << std::setprecision(10) << "Info: " << info << '\n';
        std::cout << "Solution:\n";
        for(const auto i : b) std::cout << i << '\n';
    };

    print();

    N = 20;

    populate();
    info = solver.solve({N, N, ia.data(), ja.data(), a.data()}, {N, NRHS, b.data()});
    print();

    return info;
#else
    std::cerr << "MKL not enabled.\n";
    return 0;
#endif
}

//! @}
