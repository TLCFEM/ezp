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

#pragma once

#include "ezp.h"

#include <array>
#include <atomic>
#include <cmath>
#include <ranges>
#include <vector>

namespace ezp {
    template<typename T> constexpr auto always_false_v = false;

    template<typename T> concept floating_t = std::is_same_v<T, float> || std::is_same_v<T, double>;
    template<typename T> concept complex_t = std::is_same_v<T, std::complex<typename T::value_type>> && floating_t<typename T::value_type>;
    template<typename T> concept data_t = floating_t<T> || complex_t<T>;
    template<typename T> concept index_t = std::is_same_v<T, std::int32_t> || std::is_same_v<T, std::int64_t>;

    template<typename T> concept has_mem = requires(T t) { requires data_t<std::remove_pointer_t<decltype(t.mem())>>; };
    template<typename T> concept has_memptr = requires(T t) { requires data_t<std::remove_pointer_t<decltype(t.memptr())>>; };
    template<typename T> concept has_data_method = requires(T t) { requires data_t<std::remove_pointer_t<decltype(t.data())>>; };
    template<typename T> concept has_data_member = requires(T t) { requires data_t<std::remove_pointer_t<decltype(t.data)>>; };
    template<typename T> concept has_iterator = requires(T t) {
        requires std::ranges::contiguous_range<T>;
        requires data_t<std::remove_reference_t<decltype(*t.begin())>>;
    };
    template<typename T> concept has_data_pointer = has_mem<T> || has_memptr<T> || has_data_method<T> || has_iterator<T>;

    template<typename T> concept full_container_t = requires(T t) { requires index_t<decltype(t.n_rows)> && index_t<decltype(t.n_cols)> && has_data_pointer<T>; };
    template<typename T> concept band_container_t = requires(T t) { requires index_t<decltype(t.kl)> && index_t<decltype(t.ku)> && full_container_t<T>; };
    template<typename T> concept band_symm_container_t = requires(T t) { requires index_t<decltype(t.klu)> && full_container_t<T>; };

    template<typename T> struct WorkType {
        static_assert(!std::is_same_v<T, T>, "not defined");
    };
    template<> struct WorkType<double> {
        using type = double;
    };
    template<> struct WorkType<float> {
        using type = float;
    };
    template<> struct WorkType<complex8> {
        using type = float;
    };
    template<> struct WorkType<complex16> {
        using type = double;
    };
    template<typename T> using work_t = WorkType<T>::type;

    /**
     * @brief Common storage description for the dense matrix wrappers.
     *
     * The wrapper does not own the data. It records the matrix dimensions, a pointer
     * to contiguous column-major storage, and whether the data is already distributed
     * in the solver's internal block layout.
     *
     * @tparam DT The scalar type.
     * @tparam IT The index type.
     */
    template<data_t DT, index_t IT> struct base_mat {
        using data_type = DT;
        using index_type = IT;

        IT n_rows, n_cols;
        DT* data;
        bool distributed{};

        base_mat() = default;

        base_mat(const IT rows, const IT cols, DT* const ptr, const bool dist = false)
            : n_rows(rows)
            , n_cols(cols)
            , data(ptr)
            , distributed(dist) {}
    };

    /**
     * @brief Non-owning wrapper for a dense full matrix.
     *
     * The matrix is stored in column-major order. In the usual calling convention,
     * only the root process stores the data; other processes pass the same dimensions
     * with a `nullptr` data pointer.
     *
     * @tparam DT The scalar type.
     * @tparam IT The index type.
     */
    template<data_t DT, index_t IT> struct full_mat : base_mat<DT, IT> {
        using base_mat<DT, IT>::base_mat;
    };

    /**
     * @brief Non-owning wrapper for a dense general band matrix.
     *
     * The matrix is stored in the `ScaLAPACK` band layout with `kl` sub-diagonals and
     * `ku` super-diagonals. Use the solver's nested `indexer` to compute offsets.
     *
     * @tparam DT The scalar type.
     * @tparam IT The index type.
     */
    template<data_t DT, index_t IT> struct band_mat : base_mat<DT, IT> {
        IT kl, ku;

        band_mat() = default;

        band_mat(const IT rows, const IT cols, const IT kl, const IT ku, DT* const ptr, const bool dist = false)
            : base_mat<DT, IT>(rows, cols, ptr, dist)
            , kl(kl)
            , ku(ku) {}
    };

    /**
     * @brief Non-owning wrapper for a dense symmetric band matrix.
     *
     * Only one triangular half is stored, with `klu` sub-diagonals or super-diagonals
     * depending on the solver's `UPLO` template argument. Use the solver's nested
     * `indexer` to compute offsets.
     *
     * @tparam DT The scalar type.
     * @tparam IT The index type.
     */
    template<data_t DT, index_t IT> struct band_symm_mat : base_mat<DT, IT> {
        IT klu;

        band_symm_mat() = default;

        band_symm_mat(const IT rows, const IT cols, const IT klu, DT* const ptr, const bool dist = false)
            : base_mat<DT, IT>(rows, cols, ptr, dist)
            , klu(klu) {}
    };

    template<typename T> concept wrapper_t = requires(T t) {
        requires std::is_same_v<T, full_mat<typename T::data_type, typename T::index_type>> || std::is_same_v<T, band_mat<typename T::data_type, typename T::index_type>> || std::is_same_v<T, band_symm_mat<typename T::data_type, typename T::index_type>>;
    };

    template<index_t IT> using desc = std::array<IT, 9>;

    class blacs_base {
    protected:
        inline static std::atomic_bool RELEASED{false};
        inline static std::atomic_bool FINALIZE{true};
    };

    template<index_t IT = int_t> class blacs_env final : blacs_base {
        IT _rank{-1}, _size{-1};

    public:
        blacs_env() { detail::blacs_pinfo(&_rank, &_size); }

        ~blacs_env() {
            if(RELEASED.exchange(true, std::memory_order_acq_rel)) return;
            const int_t not_done = FINALIZE.load(std::memory_order_relaxed) ? 0 : 1;
            detail::blacs_exit(&not_done);
        }

        static void do_not_manage_mpi() { FINALIZE.store(false, std::memory_order_relaxed); }

        [[nodiscard]] auto rank() const { return _rank; }
        [[nodiscard]] auto size() const { return _size; }
    };

    /**
     * @brief Retrieves a constant reference to a static instance of blacs_env.
     *
     * This function returns a constant reference to a static instance of the
     * blacs_env class template, which is scoped to the template parameter IT.
     * The static instance ensures that the environment is initialized only once
     * and shared across all calls to this function with the same template parameter.
     *
     * @tparam IT The index type used to instantiate the blacs_env template.
     * @return A constant reference to the static blacs_env instance.
     */
    template<index_t IT = int_t> const auto& get_env() {
        static const blacs_env<IT> scoped_env;

        return scoped_env;
    }

    template<index_t IT> class blacs_context final {
        static constexpr IT ZERO{0}, ONE{1}, NEGONE{-1};
        static constexpr char SCOPE = 'A', TOP = ' ';

        char layout{'R'};

        IT info{-1};

        auto init() {
            detail::blacs_get(&NEGONE, &ZERO, &context);
            detail::blacs_gridinit(&context, &layout, &n_rows, &n_cols);
            detail::blacs_pinfo(&rank, &size);
            detail::blacs_gridinfo(&context, &n_rows, &n_cols, &my_row, &my_col);
        }

        auto release() {
            if(context >= 0) detail::blacs_gridexit(&context);
        }

        /**
         * @brief Copies data from matrix A to matrix B using BLACS/ScaLAPACK functions.
         *
         * This function transfers data between distributed matrices that may have different
         * distributions in the process grid. It uses pxgemr2d_ routines from ScaLAPACK.
         *
         * @tparam DT The data type of the matrices (float or double)
         * @param A Pointer to source matrix
         * @param desc_a Array descriptor for matrix A
         * @param B Pointer to destination matrix
         * @param desc_b Array descriptor for matrix B
         *
         * @note The function automatically selects between double and float implementations
         *       based on the template parameter DT.
         * @note The matrices must be valid and properly distributed according to their descriptors.
         */
        template<data_t DT> auto copy_to(const DT* A, const IT* desc_a, DT* B, const IT* desc_b) {
            // ReSharper disable CppCStyleCast
            if(std::is_same_v<DT, double>) {
                using E = double;
                detail::pdgemr2d(desc_a + 2, desc_a + 3, (E*)A, &ONE, &ONE, desc_a, (E*)B, &ONE, &ONE, desc_b, &context);
            }
            else if(std::is_same_v<DT, float>) {
                using E = float;
                detail::psgemr2d(desc_a + 2, desc_a + 3, (E*)A, &ONE, &ONE, desc_a, (E*)B, &ONE, &ONE, desc_b, &context);
            }
            else if(std::is_same_v<DT, complex16>) {
                using E = complex16;
                detail::pzgemr2d(desc_a + 2, desc_a + 3, (E*)A, &ONE, &ONE, desc_a, (E*)B, &ONE, &ONE, desc_b, &context);
            }
            else if(std::is_same_v<DT, complex8>) {
                using E = complex8;
                detail::pcgemr2d(desc_a + 2, desc_a + 3, (E*)A, &ONE, &ONE, desc_a, (E*)B, &ONE, &ONE, desc_b, &context);
            }
            // ReSharper restore CppCStyleCast
        }

        template<data_t DT> auto send_scalar(const DT value, const IT rdest, const IT cdest) const {
            auto buffer = value;
            // ReSharper disable CppCStyleCast
            if constexpr(std::is_same_v<DT, double>) {
                using E = double;
                detail::dgesd2d(&context, &ONE, &ONE, (E*)&buffer, &ONE, &rdest, &cdest);
            }
            else if constexpr(std::is_same_v<DT, float>) {
                using E = float;
                detail::sgesd2d(&context, &ONE, &ONE, (E*)&buffer, &ONE, &rdest, &cdest);
            }
            else if constexpr(std::is_same_v<DT, complex16>) {
                using E = complex16;
                detail::zgesd2d(&context, &ONE, &ONE, (E*)&buffer, &ONE, &rdest, &cdest);
            }
            else if constexpr(std::is_same_v<DT, complex8>) {
                using E = complex8;
                detail::cgesd2d(&context, &ONE, &ONE, (E*)&buffer, &ONE, &rdest, &cdest);
            }
            // ReSharper restore CppCStyleCast
        }

        template<data_t DT> auto receive_scalar(DT& value, const IT rsrc, const IT csrc) const {
            // ReSharper disable CppCStyleCast
            if constexpr(std::is_same_v<DT, double>) {
                using E = double;
                detail::dgerv2d(&context, &ONE, &ONE, (E*)&value, &ONE, &rsrc, &csrc);
            }
            else if constexpr(std::is_same_v<DT, float>) {
                using E = float;
                detail::sgerv2d(&context, &ONE, &ONE, (E*)&value, &ONE, &rsrc, &csrc);
            }
            else if constexpr(std::is_same_v<DT, complex16>) {
                using E = complex16;
                detail::zgerv2d(&context, &ONE, &ONE, (E*)&value, &ONE, &rsrc, &csrc);
            }
            else if constexpr(std::is_same_v<DT, complex8>) {
                using E = complex8;
                detail::cgerv2d(&context, &ONE, &ONE, (E*)&value, &ONE, &rsrc, &csrc);
            }
            // ReSharper restore CppCStyleCast
        }

    public:
        IT n_rows, n_cols, context{-1}, rank{-1}, size{-1}, my_row{-1}, my_col{-1};

        blacs_context()
            : blacs_context(get_env<IT>().size(), 1) {}

        explicit blacs_context(const char order)
            : layout(order)
            , n_rows(-1)
            , n_cols(-1) {
            const auto& env = get_env<IT>();
            n_rows = std::max(IT{1}, static_cast<IT>(std::sqrt(env.size())));
            n_cols = env.size() / n_rows;
            init();
        }

        blacs_context(const IT rows, const IT cols, const char order = 'R')
            : layout(order)
            , n_rows(rows)
            , n_cols(cols) { init(); }

        blacs_context(const blacs_context& other)
            : layout(other.layout)
            , n_rows(other.n_rows)
            , n_cols(other.n_cols) { init(); }

        blacs_context(blacs_context&&) noexcept = delete;
        blacs_context& operator=(const blacs_context&) = delete;
        blacs_context& operator=(blacs_context&&) noexcept = delete;

        ~blacs_context() { release(); }

        /**
         * @brief Generates a descriptor for a global matrix.
         *
         * This function initializes and returns a descriptor for a global matrix
         * with the specified number of rows and columns.
         *
         * @tparam IT The integer type used for matrix dimensions.
         * @param num_rows The number of rows in the global matrix.
         * @param num_cols The number of columns in the global matrix.
         * @return A descriptor for the global matrix.
         */
        auto desc_g(const IT num_rows, const IT num_cols) {
            desc<IT> desc_t{};

            detail::descinit(desc_t.data(), &num_rows, &num_cols, &num_rows, &num_cols, &ZERO, &ZERO, &context, &num_rows, &info);

            return desc_t;
        }

        /**
         * @brief Generates a descriptor for a local matrix.
         *
         * This function initializes a descriptor for a local matrix with the given dimensions
         * and block sizes.
         *
         * @tparam IT The integer type used for matrix dimensions and block sizes.
         * @param num_rows The number of rows in the global matrix.
         * @param num_cols The number of columns in the global matrix.
         * @param row_block The block size in the row dimension.
         * @param col_block The block size in the column dimension.
         * @param lead The leading dimension of the local matrix.
         * @return A descriptor for the local matrix.
         */
        auto desc_l(const IT num_rows, const IT num_cols, const IT row_block, const IT col_block, const IT lead) {
            desc<IT> desc_t{};

            const auto loc_lead = std::max(IT{1}, lead);
            detail::descinit(desc_t.data(), &num_rows, &num_cols, &row_block, &col_block, &ZERO, &ZERO, &context, &loc_lead, &info);

            return desc_t;
        }

        auto desc_l(const IT num_rows, const IT num_cols, const IT block, const IT lead) { return desc_l(num_rows, num_cols, block, block, lead); }

        template<data_t DT> auto scatter(const full_mat<DT, IT>& A, const desc<IT>& desc_a, std::vector<DT>& B, const desc<IT>& desc_b) {
            if(!A.distributed) return copy_to(A.data, desc_a.data(), B.data(), desc_b.data());

            for(auto i = 0u; i < B.size(); ++i) B[i] = A.data[i];
        }

        template<data_t DT> auto gather(const std::vector<DT>& A, const desc<IT>& desc_a, const full_mat<DT, IT>& B, const desc<IT>& desc_b) {
            if(!B.distributed) return copy_to(A.data(), desc_a.data(), B.data, desc_b.data());

            for(auto i = 0u; i < A.size(); ++i) B.data[i] = A[i];
        }

        auto copy_to(const IT* A, const IT* desc_a, IT* B, const IT* desc_b) { detail::pigemr2d(desc_a + 2, desc_a + 3, A, &ONE, &ONE, desc_a, B, &ONE, &ONE, desc_b, &context); }

        [[nodiscard]] bool is_valid() const { return my_row >= 0 && my_col >= 0; }

        /**
         * @brief Computes the row block size.
         */
        [[nodiscard]] auto row_block(const IT n) const { return std::max(IT{1}, n / n_rows); }

        /**
         * @brief Computes the column block size.
         */
        [[nodiscard]] auto col_block(const IT n) const { return std::max(IT{1}, n / n_cols); }

        /**
         * @brief Computes the number of local rows of the current process.
         *
         * This function calculates the number of rows of the current process
         * in a distributed matrix using the `numroc` function.
         *
         * @param n The total number of rows in the global matrix.
         * @param nb The block size used for the distribution.
         * @return The number of local rows of the current process.
         */
        [[nodiscard]] auto rows(const IT n, const IT nb) const { return detail::numroc(&n, &nb, &my_row, &ZERO, &n_rows); }

        /**
         * @brief Computes the number of local columns of the current process.
         *
         * This function calculates the number of columns of the current process
         * in a distributed matrix using the `numroc` function.
         *
         * @param n The total number of columns in the global matrix.
         * @param nb The block size used for the distribution.
         * @return The number of local columns of the calling process.
         */
        [[nodiscard]] auto cols(const IT n, const IT nb) const { return detail::numroc(&n, &nb, &my_col, &ZERO, &n_cols); }

        /**
         * @brief Perform the global amx operation.
         *
         * This function takes an integer number, which may be different on each process,
         * and computes the maximum value across all processes.
         * The result is broadcast to all processes.
         *
         * For example, if the input number is 0, 1, 2, 3 on four processes, this function
         * will return 3 on all processes.
         *
         * @param number The integer number to be updated.
         * @return The updated integer number.
         */
        [[nodiscard]] IT amx(IT number) const {
            detail::igamx2d(&context, &SCOPE, &TOP, &ONE, &ONE, &number, &ONE, nullptr, nullptr, &NEGONE, &NEGONE, &NEGONE);
            return number;
        }

        /**
         * @brief Perform the global amn operation.
         *
         * This function takes an integer number, which may be different on each process,
         * and computes the minimum value across all processes.
         * The result is broadcast to all processes.
         *
         * For example, if the input number is 0, 1, 2, 3 on four processes, this function
         * will return 0 on all processes.
         *
         * @param number The integer number to be updated.
         * @return The updated integer number.
         */
        [[nodiscard]] IT amn(IT number) const {
            detail::igamn2d(&context, &SCOPE, &TOP, &ONE, &ONE, &number, &ONE, nullptr, nullptr, &NEGONE, &NEGONE, &NEGONE);
            return number;
        }

        /**
         * @brief Computes the local index of a global index in a block-cyclic distribution.
         *
         * @param global The global zero-based index.
         * @param block The block size.
         * @param np The number of processes in the distribution.
         * @return The local zero-based index on the owning process.
         */
        static auto local_index(const IT global, const IT block, const IT np) {
            return block * (global / (block * np)) + global % block;
        }

        /**
         * @brief Returns the process owning a global index in a block-cyclic distribution.
         *
         * @param global The global zero-based index.
         * @param block The block size.
         * @param np The number of processes in the distribution.
         * @return The zero-based process index owning @p global.
         */
        static auto owner(const IT global, const IT block, const IT np) {
            return (global / block) % np;
        }

        /**
         * @brief Multiplies the locally owned entries of the diagonal of a square factor matrix.
         *
         * The matrix is assumed to be distributed block-cyclically with the same
         * block size in both dimensions. The local storage is column-major with the
         * given leading dimension.
         *
         * @tparam DT The scalar type.
         * @param a The local factor matrix.
         * @param n The global matrix order.
         * @param block The block size.
         * @param lead The leading dimension of the local storage.
         * @return The product of the diagonal entries owned by this process.
         */
        template<data_t DT> [[nodiscard]] auto local_diagonal_product(const std::vector<DT>& a, const IT n, const IT block, const IT lead) const {
            auto product = DT{1};

            const auto local_cols = cols(n, block);
            for(auto j = IT{0}; j < local_cols; ++j) {
                const auto global = block * n_cols * (j / block) + my_col * block + j % block;
                if(global >= n) continue;
                if(owner(global, block, n_rows) != my_row) continue;
                const auto i = local_index(global, block, n_rows);
                product *= a[i + j * lead];
            }

            return product;
        }

        /**
         * @brief Computes the sign of the row permutation encoded by a local pivot array.
         *
         * The pivot array follows the ScaLAPACK convention of `p?getrf`, where entry
         * `i` is the global row (one-based) that local row `i` was interchanged with.
         *
         * @tparam DT The scalar type used for the returned sign.
         * @param ipiv The local pivot array.
         * @param n The global matrix order.
         * @param block The block size.
         * @return `1` for an even permutation, `-1` for an odd permutation.
         */
        template<data_t DT> [[nodiscard]] auto local_pivot_sign(const std::vector<IT>& ipiv, const IT n, const IT block) const -> DT {
            // The pivot array is replicated across each process row. Only one
            // process column may contribute the sign of that row's swaps,
            // otherwise the accumulated sign would be raised to a power.
            if(my_col != 0) return DT{1};

            auto swaps = IT{0};

            const auto local_rows = rows(n, block);
            for(auto i = IT{0}; i < local_rows; ++i) {
                const auto global = block * n_rows * (i / block) + my_row * block + i % block;
                if(ipiv[i] != global + 1) ++swaps;
            }

            return (swaps % 2 == 0) ? DT{1} : DT{-1};
        }

        /**
         * @brief Computes the product of one scalar per process over the whole grid.
         *
         * The local scalars are gathered on the root process, multiplied, and the
         * result is broadcast back to every process. This is used, for example, to
         * combine the local diagonal products of a distributed factorization when
         * computing a determinant.
         *
         * @tparam DT The scalar type, one of `float`, `double`, `complex8`, `complex16`.
         * @param local The local contribution to the product.
         * @return The global product on every process.
         */
        template<data_t DT> [[nodiscard]] auto allreduce_product(const DT local) const {
            auto result = local;

            if(!is_valid() || n_rows <= 0 || n_cols <= 0) return result;

            if(0 == my_row && 0 == my_col) {
                for(auto I = IT{0}; I < n_rows; ++I)
                    for(auto J = IT{0}; J < n_cols; ++J) {
                        if(0 == I && 0 == J) continue;
                        DT remote{};
                        receive_scalar(remote, I, J);
                        result *= remote;
                    }

                for(auto I = IT{0}; I < n_rows; ++I)
                    for(auto J = IT{0}; J < n_cols; ++J) {
                        if(0 == I && 0 == J) continue;
                        send_scalar(result, I, J);
                    }
            }
            else {
                send_scalar(local, ZERO, ZERO);
                receive_scalar(result, ZERO, ZERO);
            }

            return result;
        }
    };
} // namespace ezp
