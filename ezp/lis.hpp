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
 * @class lis
 * @brief Iterative solver for general sparse matrices.
 *
 * It solves the system of linear equations `A * X = B` with a general sparse matrix `A`.
 * The RHS matrix `B` is a dense matrix.
 *
 * The example usage can be seen as follows.
 *
 * @include example.lis.cpp
 *
 * @author tlc
 * @date 23/03/2025
 * @version 1.1.0
 * @file lis.hpp
 * @{
 */

#ifndef LIS_HPP
#define LIS_HPP

#include "abstract/sparse_solver.hpp"

#include <mpl/mpl.hpp>

#include <lis.h>

// lis.h exports a few convenience macros that would otherwise leak into user
// code (and into std::conj in particular).
#undef _max
#undef _min
#undef conj

#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

static_assert(std::is_same_v<LIS_SCALAR, double>, "the ezp LIS wrapper only supports double precision");
static_assert(sizeof(LIS_INT) == sizeof(int_t), "LIS and ezp must use the same index width");

namespace ezp {
    namespace detail {
        struct lis_env {
            const mpl::communicator& comm_world{mpl::environment::comm_world()};

            lis_env() {
                lis_do_not_handle_mpi();

                // lis_initialize() dereferences both pointers, and lis_arg2args()
                // accepts argc == 0 together with argv == nullptr.
                int argc = 0;
                char** argv = nullptr;
                lis_initialize(&argc, &argv);
            }
            ~lis_env() { lis_finalize(); }

            [[nodiscard]] auto rank() const { return comm_world.rank(); }

            [[nodiscard]] auto native_handle() const { return comm_world.native_handle(); }
        };

        inline auto& get_lis_env() {
            static const lis_env env;
            return env;
        }

        inline auto reduce_error(const mpl::communicator& comm, LIS_INT error) -> LIS_INT {
            comm.allreduce(mpl::max<LIS_INT>(), error);
            return error;
        }

        template<typename T> auto scatter_v(const mpl::communicator& comm, const int root, const T* send_data, const std::vector<LIS_INT>& counts, const std::vector<LIS_INT>& displs, T* recv_data, const LIS_INT recv_count) {
            mpl::contiguous_layouts<T> send_layouts;
            mpl::displacements send_displs;

            const auto nprocs = comm.size();
            for(auto I = 0; I < nprocs; ++I) {
                const auto index = static_cast<std::size_t>(I);
                send_layouts.push_back(mpl::contiguous_layout<T>(static_cast<std::size_t>(counts[index])));
                send_displs.push_back(static_cast<MPI_Aint>(displs[index]) * static_cast<MPI_Aint>(sizeof(T)));
            }

            const mpl::contiguous_layout<T> recv_layout(static_cast<std::size_t>(recv_count));
            comm.scatterv(root, send_data, send_layouts, send_displs, recv_data, recv_layout);
        }

        template<typename T> auto gather_v(const mpl::communicator& comm, const int root, const T* send_data, const LIS_INT send_count, T* recv_data, const std::vector<LIS_INT>& counts, const std::vector<LIS_INT>& displs) {
            const mpl::contiguous_layout<T> send_layout(static_cast<std::size_t>(send_count));

            mpl::contiguous_layouts<T> recv_layouts;
            mpl::displacements recv_displs;

            const auto nprocs = comm.size();
            for(auto I = 0; I < nprocs; ++I) {
                const auto index = static_cast<std::size_t>(I);
                recv_layouts.push_back(mpl::contiguous_layout<T>(static_cast<std::size_t>(counts[index])));
                recv_displs.push_back(static_cast<MPI_Aint>(displs[index]) * static_cast<MPI_Aint>(sizeof(T)));
            }

            comm.gatherv(root, send_data, send_layout, recv_data, recv_layouts, recv_displs);
        }

        class lis_matrix final {
            LIS_MATRIX a_mat{};

            bool is_set = false;

            LIS_INT n{0}, local_n{0};
            LIS_INT is{0}, ie{0};

            std::vector<LIS_INT> row_ptr;
            std::vector<LIS_INT> col_idx;
            std::vector<LIS_SCALAR> data;

            auto unset() {
                if(a_mat) {
                    if(is_set) lis_matrix_unset(a_mat);
                    lis_matrix_destroy(a_mat);
                    a_mat = nullptr;
                }

                is_set = false;
                n = local_n = is = ie = 0;
                row_ptr.clear();
                col_idx.clear();
                data.clear();
            }

            auto create() { return lis_matrix_create(get_lis_env().native_handle(), &a_mat); }

        public:
            lis_matrix() = default;

            lis_matrix(const lis_matrix&)
                : lis_matrix() {}
            lis_matrix(lis_matrix&&) = delete;
            lis_matrix& operator=(const lis_matrix&) = delete;
            lis_matrix& operator=(lis_matrix&&) = delete;

            ~lis_matrix() { unset(); }

            [[nodiscard]] auto get() const { return a_mat; }
            [[nodiscard]] auto global_n() const { return n; }
            [[nodiscard]] auto local_n_rows() const { return local_n; }
            [[nodiscard]] auto row_begin() const { return is; }
            [[nodiscard]] auto row_end() const { return ie; }

            auto set(const sparse_csr_mat<LIS_SCALAR, int_t>& A) -> LIS_INT {
                unset();

                const auto& comm = get_lis_env().comm_world;
                const auto nprocs = comm.size();
                const auto rank = comm.rank();

                LIS_INT error = LIS_SUCCESS;

                // All ranks must describe the same global system.
                auto n_min = A.n, n_max = A.n;
                comm.allreduce(mpl::min<int_t>(), n_min);
                comm.allreduce(mpl::max<int_t>(), n_max);

                if(n_min != n_max || n_min <= 0) return LIS_ERR_ILL_ARG;

                n = static_cast<LIS_INT>(n_min);

                // LIS itself requires at least one row per process.
                if(n < static_cast<LIS_INT>(nprocs)) return LIS_ERR_ILL_ARG;

                // A matrix with a local row count smaller than the global size is
                // treated as already distributed.  The usual ezp convention of a
                // root-only matrix (n_local == n, or the default n_local == 0)
                // selects the centralized path below.
                int_t distributed = A.n_local > 0 && A.n_local < A.n ? 1 : 0;
                comm.allreduce(mpl::max<int_t>(), distributed);

                if(0 != distributed) {
                    std::vector<int_t> local_sizes(static_cast<std::size_t>(nprocs));
                    comm.allgather(A.n_local, local_sizes.data());

                    int_t total = 0;
                    for(const auto local_size : local_sizes) total += local_size;

                    if(total != n_min || A.n_local <= 0) error = LIS_ERR_ILL_ARG;
                    error = reduce_error(comm, error);
                    if(0 != error) return error;
                }

                error = create();
                error = reduce_error(comm, error);
                if(0 != error) {
                    unset();
                    return error;
                }

                if(0 != distributed)
                    error = lis_matrix_set_size(a_mat, static_cast<LIS_INT>(A.n_local), n);
                else
                    error = lis_matrix_set_size(a_mat, 0, n);

                error = reduce_error(comm, error);
                if(0 != error) {
                    unset();
                    return error;
                }

                error = lis_matrix_get_range(a_mat, &is, &ie);
                error = reduce_error(comm, error);
                if(0 != error) {
                    unset();
                    return error;
                }

                local_n = ie - is;

                if(0 != distributed && local_n != static_cast<LIS_INT>(A.n_local)) error = LIS_ERR_ILL_ARG;

                // LIS assumes that distributed row blocks are stored in rank order.
                std::vector<LIS_INT> starts(static_cast<std::size_t>(nprocs)), ends(static_cast<std::size_t>(nprocs));
                comm.allgather(is, starts.data());
                comm.allgather(ie, ends.data());

                for(auto I = 0; I < nprocs; ++I) {
                    const auto index = static_cast<std::size_t>(I);
                    if(starts[index] != (0 == I ? 0 : ends[index - 1])) error = LIS_ERR_ILL_ARG;
                }
                if(starts.front() != 0 || ends.back() != n) error = LIS_ERR_ILL_ARG;

                error = reduce_error(comm, error);
                if(0 != error) {
                    unset();
                    return error;
                }

                if(0 == distributed) {
                    // The root owns the complete matrix.  Convert its row pointers
                    // and column indices once, then scatter contiguous row blocks.
                    std::vector<LIS_INT> full_row_ptr;
                    std::vector<LIS_INT> full_col_idx;

                    if(0 == rank) {
                        if(A.row_ptr == nullptr || A.nnz < 0 || A.row_ptr[0] != 0 || A.row_ptr[A.n] != A.nnz)
                            error = LIS_ERR_ILL_ARG;
                        else {
                            for(int_t I = 0; I < A.n; ++I)
                                if(A.row_ptr[I] > A.row_ptr[I + 1]) {
                                    error = LIS_ERR_ILL_ARG;
                                    break;
                                }
                        }

                        if(0 == error && A.nnz > 0 && (A.col_idx == nullptr || A.data == nullptr)) error = LIS_ERR_ILL_ARG;

                        if(0 == error)
                            for(int_t K = 0; K < A.nnz; ++K)
                                if(A.col_idx[K] < 0 || A.col_idx[K] >= A.n) {
                                    error = LIS_ERR_ILL_ARG;
                                    break;
                                }

                        if(0 == error) {
                            full_row_ptr.assign(A.row_ptr, A.row_ptr + A.n + 1);
                            if(A.nnz > 0) full_col_idx.assign(A.col_idx, A.col_idx + A.nnz);
                        }
                    }

                    error = reduce_error(comm, error);
                    if(0 != error) {
                        unset();
                        return error;
                    }

                    row_ptr.resize(static_cast<std::size_t>(local_n + 1));

                    std::vector<LIS_INT> row_counts(static_cast<std::size_t>(nprocs)), row_displs(static_cast<std::size_t>(nprocs));
                    for(auto I = 0; I < nprocs; ++I) {
                        const auto index = static_cast<std::size_t>(I);
                        row_counts[index] = ends[index] - starts[index] + 1;
                        row_displs[index] = starts[index];
                    }

                    scatter_v(comm, 0, full_row_ptr.data(), row_counts, row_displs, row_ptr.data(), local_n + 1);

                    // Each block starts with its global offset; LIS wants local
                    // pointers starting at zero.
                    const auto offset = row_ptr.front();
                    for(auto& entry : row_ptr) entry -= offset;

                    if(row_ptr.back() < 0) error = LIS_ERR_ILL_ARG;
                    error = reduce_error(comm, error);
                    if(0 != error) {
                        unset();
                        return error;
                    }

                    std::vector<LIS_INT> nnz_counts(static_cast<std::size_t>(nprocs), 0);
                    std::vector<LIS_INT> nnz_displs(static_cast<std::size_t>(nprocs), 0);

                    if(0 == rank)
                        for(auto I = 0; I < nprocs; ++I) {
                            const auto index = static_cast<std::size_t>(I);
                            nnz_counts[index] = full_row_ptr[ends[index]] - full_row_ptr[starts[index]];
                        }

                    comm.bcast(0, nnz_counts.data(), mpl::contiguous_layout<LIS_INT>(static_cast<std::size_t>(nprocs)));

                    LIS_INT total_nnz = 0;
                    for(auto I = 0; I < nprocs; ++I) {
                        const auto index = static_cast<std::size_t>(I);
                        nnz_displs[index] = total_nnz;
                        total_nnz += nnz_counts[index];
                    }

                    const auto local_nnz = nnz_counts[static_cast<std::size_t>(rank)];
                    if(row_ptr.back() != local_nnz) error = LIS_ERR_ILL_ARG;
                    error = reduce_error(comm, error);
                    if(0 != error) {
                        unset();
                        return error;
                    }

                    col_idx.resize(static_cast<std::size_t>(local_nnz));
                    data.resize(static_cast<std::size_t>(local_nnz));

                    scatter_v(comm, 0, full_col_idx.data(), nnz_counts, nnz_displs, col_idx.data(), local_nnz);
                    scatter_v(comm, 0, A.data, nnz_counts, nnz_displs, data.data(), local_nnz);
                }
                else {
                    // Every rank already owns its row block; the column indices
                    // use global numbering, as required by LIS.
                    if(A.n_local <= 0 || A.row_ptr == nullptr || A.nnz < 0 || A.row_ptr[0] != 0 || A.row_ptr[A.n_local] != A.nnz)
                        error = LIS_ERR_ILL_ARG;

                    if(0 == error && A.nnz > 0 && (A.col_idx == nullptr || A.data == nullptr)) error = LIS_ERR_ILL_ARG;

                    if(0 == error)
                        for(int_t I = 0; I < A.n_local; ++I)
                            if(A.row_ptr[I] > A.row_ptr[I + 1]) {
                                error = LIS_ERR_ILL_ARG;
                                break;
                            }

                    if(0 == error)
                        for(int_t K = 0; K < A.nnz; ++K)
                            if(A.col_idx[K] < 0 || A.col_idx[K] >= A.n) {
                                error = LIS_ERR_ILL_ARG;
                                break;
                            }

                    error = reduce_error(comm, error);
                    if(0 != error) {
                        unset();
                        return error;
                    }

                    row_ptr.assign(A.row_ptr, A.row_ptr + A.n_local + 1);
                    if(A.nnz > 0) {
                        col_idx.assign(A.col_idx, A.col_idx + A.nnz);
                        data.assign(A.data, A.data + A.nnz);
                    }
                }

                const auto local_nnz = row_ptr.back();

                error = lis_matrix_set_csr_external(local_nnz, row_ptr.data(), col_idx.data(), data.data(), a_mat);
                error = reduce_error(comm, error);
                if(0 != error) {
                    unset();
                    return error;
                }

                error = lis_matrix_assemble(a_mat);
                error = reduce_error(comm, error);
                if(0 != error) {
                    unset();
                    return error;
                }

                is_set = true;

                return LIS_SUCCESS;
            }
        };

        class lis_vector final {
            LIS_VECTOR v{};

            LIS_INT is{0}, ie{0}, local_n{0}, global_n{0};

        public:
            lis_vector() = default;
            explicit lis_vector(const LIS_INT local_n, const LIS_INT global_n) { create(local_n, global_n); }

            lis_vector(const lis_vector&) = delete;
            lis_vector(lis_vector&&) = delete;
            lis_vector& operator=(const lis_vector&) = delete;
            lis_vector& operator=(lis_vector&&) = delete;

            ~lis_vector() {
                if(v) {
                    lis_vector_unset(v);
                    lis_vector_destroy(v);
                }
            }

            [[nodiscard]] auto get() const { return v; }
            [[nodiscard]] auto local_n_rows() const { return local_n; }

            auto create(const LIS_INT local_n_rows, const LIS_INT global_n_rows) -> LIS_INT {
                if(v) {
                    lis_vector_unset(v);
                    lis_vector_destroy(v);
                    v = nullptr;
                }

                is = ie = local_n = global_n = 0;

                auto error = lis_vector_create(get_lis_env().native_handle(), &v);
                if(0 != error) {
                    v = nullptr;
                    return error;
                }

                error = lis_vector_set_size(v, local_n_rows, global_n_rows);
                if(0 != error) {
                    lis_vector_destroy(v);
                    v = nullptr;
                    return error;
                }

                error = lis_vector_get_range(v, &is, &ie);
                if(0 != error) return error;

                local_n = ie - is;
                global_n = global_n_rows;

                return LIS_SUCCESS;
            }

            auto set_local(const LIS_SCALAR* values) -> LIS_INT {
                if(0 == local_n) return LIS_SUCCESS;
                return lis_vector_set_values2(LIS_INS_VALUE, is, local_n, const_cast<LIS_SCALAR*>(values), v);
            }

            auto get_local(LIS_SCALAR* values) const -> LIS_INT {
                if(0 == local_n) return LIS_SUCCESS;
                return lis_vector_get_values(v, is, local_n, values);
            }

            auto zero_local() -> LIS_INT { return lis_vector_set_all(0.0, v); }
        };

        class lis_solver final {
            LIS_SOLVER solver{};

        public:
            lis_solver() { lis_solver_create(&solver); }

            lis_solver(const lis_solver&)
                : lis_solver() {}
            lis_solver(lis_solver&&) = delete;
            lis_solver& operator=(const lis_solver&) = delete;
            lis_solver& operator=(lis_solver&&) = delete;

            ~lis_solver() { lis_solver_destroy(solver); }

            explicit lis_solver(const std::string_view setting)
                : lis_solver() { set_option(setting); }

            void set_option(const std::string_view setting) const {
                // LIS may modify the option text while parsing it.
                std::string option{setting};
                lis_solver_set_option(option.data(), solver);
            }

            [[nodiscard]] auto solve(const lis_matrix& A, const lis_vector& B, const lis_vector& X) const { return lis_solve(A.get(), B.get(), X.get(), solver); }
        };

        class lis_base {
        protected:
            const lis_env& env = get_lis_env();

            [[nodiscard]] auto sync_error(const LIS_INT error) const { return reduce_error(env.comm_world, error); }

        public:
            lis_base() = default;
        };
    } // namespace detail

    class lis final : public detail::lis_base {
        detail::lis_solver solver;
        detail::lis_matrix a_loc;

    public:
        lis() = default;

        explicit lis(const std::string_view setting)
            : solver(setting) {}

        void set_option(const std::string_view setting) const { solver.set_option(setting); }

        auto solve(sparse_csr_mat<LIS_SCALAR, int_t>&& A, full_mat<LIS_SCALAR, int_t>&& B) {
            const auto error = a_loc.set(A);

            if(0 != error) return error;

            return solve(std::move(B));
        }

        LIS_INT solve(full_mat<LIS_SCALAR, int_t>&& B) const {
            const auto& comm = env.comm_world;
            const auto nprocs = comm.size();
            const auto rank = comm.rank();

            LIS_INT error = LIS_SUCCESS;

            if(a_loc.global_n() <= 0 || B.n_rows != a_loc.global_n() || (0 == rank && B.n_cols > 0 && B.data == nullptr)) error = LIS_ERR_ILL_ARG;

            // The number of right-hand sides drives the loop below, so every rank
            // must agree on it.
            auto nrhs_min = B.n_cols, nrhs_max = B.n_cols;
            comm.allreduce(mpl::min<int_t>(), nrhs_min);
            comm.allreduce(mpl::max<int_t>(), nrhs_max);
            if(nrhs_min != nrhs_max || nrhs_min < 0) error = LIS_ERR_ILL_ARG;

            error = sync_error(error);
            if(0 != error) return error;

            const auto n = a_loc.global_n();
            const auto local_n = a_loc.local_n_rows();
            const auto is = a_loc.row_begin();
            const auto ie = a_loc.row_end();

            std::vector<LIS_INT> starts(static_cast<std::size_t>(nprocs)), ends(static_cast<std::size_t>(nprocs));
            std::vector<LIS_INT> counts(static_cast<std::size_t>(nprocs)), displs(static_cast<std::size_t>(nprocs));

            comm.allgather(is, starts.data());
            comm.allgather(ie, ends.data());

            for(auto I = 0; I < nprocs; ++I) {
                const auto index = static_cast<std::size_t>(I);
                counts[index] = ends[index] - starts[index];
                displs[index] = starts[index];
            }

            detail::lis_vector b_vec, x_vec;

            error = b_vec.create(local_n, n);
            error = sync_error(error);
            if(0 != error) return error;

            error = x_vec.create(local_n, n);
            error = sync_error(error);
            if(0 != error) return error;

            if(b_vec.local_n_rows() != local_n || x_vec.local_n_rows() != local_n) return sync_error(LIS_ERR_ILL_ARG);

            std::vector<LIS_SCALAR> b_local(static_cast<std::size_t>(local_n));
            std::vector<LIS_SCALAR> x_local(static_cast<std::size_t>(local_n));

            for(int_t J = 0; J < B.n_cols; ++J) {
                const auto offset = static_cast<std::size_t>(J) * static_cast<std::size_t>(n);
                const auto* send_col = 0 == rank ? B.data + offset : nullptr;
                auto* recv_col = 0 == rank ? B.data + offset : nullptr;

                detail::scatter_v(comm, 0, send_col, counts, displs, b_local.data(), local_n);

                error = b_vec.set_local(b_local.data());
                error = sync_error(error);
                if(0 != error) return error;

                error = x_vec.zero_local();
                error = sync_error(error);
                if(0 != error) return error;

                error = solver.solve(a_loc, b_vec, x_vec);
                error = sync_error(error);
                if(0 != error) return error;

                error = x_vec.get_local(x_local.data());
                error = sync_error(error);
                if(0 != error) return error;

                detail::gather_v(comm, 0, x_local.data(), local_n, recv_col, counts, displs);
            }

            return error;
        }
    };
} // namespace ezp

#endif

//! @}
