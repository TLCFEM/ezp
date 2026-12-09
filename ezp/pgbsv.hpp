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
 * @class pgbsv
 * @brief Solver for general band matrices.
 *
 * @note Although the `pgbsv` solver supports `KL=0` and/or `KU=0`, a zero (half) bandwidth
 * would lead to unwanted warning message from ScaLAPACK.
 * @note See: https://github.com/Reference-ScaLAPACK/scalapack/issues/116
 *
 * It solves the system of linear equations `A * X = B` with a general band matrix `A`.
 * The band matrix `A` has `KL` sub-diagonals and `KU` super-diagonals.
 * It shall be stored in the following format.
 * The band storage scheme is illustrated by the following example, when
 * `M=N=6`, `KL=2`, `KU=1`.
 *
 * ```
 *     .    .    .    .    .    .
 *     .    .    .    .    .    .
 *     .    .    .    .    .    .
 *     .   a12  a23  a34  a45  a56
 *    a11  a22  a33  a44  a55  a66
 *    a21  a32  a43  a54  a65   .
 *    a31  a42  a53  a64   .    .
 * ```
 *
 * The lead dimension should be `2*(KL+KU)+1`.
 *
 * With zero based indexing, for a general band matrix `A`, the element at row `i` and
 * column `j` is stored at `A[IDX(i, j)]`.
 *
 * @code
    const auto IDX = [&](const int i, const int j) {
        if(i - j > KL || j - i > KU) return -1;
        return 2 * KU + KL + i + 2 * j * (KL + KU);
    };
 * @endcode
 *
 * The example usage can be seen as follows.
 *
 * @include example.pgbsv.cpp
 *
 * @author tlc
 * @date 07/03/2025
 * @version 1.0.0
 * @file pgbsv.hpp
 * @{
 */

#pragma once

#include "abstract/band_solver.hpp"

namespace ezp {
    template<data_t DT, index_t IT> class pgbsv final : public detail::band_solver<DT, IT, band_mat<DT, IT>> {
        using base_t = detail::band_solver<DT, IT, band_mat<DT, IT>>;

        struct band_system {
            IT n{-1}, kl{-1}, ku{-1}, lead{-1}, block{-1}, lines{-1};
            desc<IT> desc1d_a{};
            std::vector<DT> a, b, work;
            std::vector<IT> ipiv;
        };

        band_system loc;

        mutable DT det_cache{1};
        mutable bool det_ready{false};
        // The pre-factorization band storage is gathered during solve, but the O(n^3)
        // serial determinant is only evaluated when det()/sign_det() is requested.
        mutable bool det_pending{false};
        std::vector<DT> det_global;

        /**
         * @brief Computes the determinant of a band matrix with partial pivoting.
         *
         * The assembled band storage is factored on the calling process following
         * the unblocked LAPACK band LU algorithm. This is only used on the root
         * process to retain the determinant of the input matrix, because the
         * distributed `p?gbtrf` factorization does not expose its pivots in a
         * directly inspectable form.
         */
        static auto serial_det(const DT* A, const IT n, const IT kl, const IT ku) -> DT {
            const auto ldab = 2 * kl + ku + 1;
            const auto kv = kl + ku;

            std::vector<DT> ab(static_cast<std::size_t>(n) * ldab, DT{0});

            for(auto J = IT{0}; J < n; ++J)
                for(auto I = std::max(IT{0}, J - ku); I <= std::min(n - 1, J + kl); ++I)
                    ab[kv + I - J + J * ldab] = A[(2 * ku + kl + I) + 2 * J * kv];

            auto determinant = DT{1};
            auto last_column = IT{0};

            for(auto J = IT{0}; J < n; ++J) {
                if(J + kv < n)
                    for(auto I = IT{0}; I < kl; ++I) ab[I + (J + kv) * ldab] = DT{0};

                const auto km = std::min(kl, n - 1 - J);

                auto pivot_offset = IT{0};
                auto pivot_value = std::abs(ab[kv + J * ldab]);

                for(auto I = IT{1}; I <= km; ++I) {
                    const auto value = std::abs(ab[kv + I + J * ldab]);
                    if(value > pivot_value) {
                        pivot_value = value;
                        pivot_offset = I;
                    }
                }

                if(pivot_value == 0) return DT{0};

                // the columns affected by previous interchanges must be tracked, otherwise
                // fill-in beyond the current pivot span is left uneliminated
                last_column = std::max(last_column, std::min(n - 1, J + ku + pivot_offset));

                const auto pivot_row = J + pivot_offset;

                if(pivot_offset != 0) {
                    determinant = -determinant;
                    for(auto C = J; C <= last_column; ++C) {
                        const auto offset = kv + C * (ldab - 1);
                        std::swap(ab[offset + J], ab[offset + pivot_row]);
                    }
                }

                const auto pivot = ab[kv + J * ldab];
                determinant *= pivot;

                if(km > 0) {
                    for(auto I = J + 1; I <= J + km; ++I) ab[kv + I - J + J * ldab] /= pivot;

                    for(auto I = J + 1; I <= J + km; ++I)
                        for(auto C = J + 1; C <= last_column; ++C)
                            ab[kv + I - C + C * ldab] -= ab[kv + I - J + J * ldab] * ab[kv + J - C + C * ldab];
                }
            }

            return determinant;
        }

        auto compute_det() {
            det_ready = false;
            det_pending = false;

            if(0 == this->ctx.rank) det_global.assign(loc.lead * loc.n, DT{0});
            else det_global.clear();

            const auto desc_l = this->trans_ctx.desc_l(loc.lead, loc.n, loc.lead, loc.block, loc.lead);
            const full_mat<DT, IT> global_mat(loc.lead, loc.n, det_global.empty() ? nullptr : det_global.data());

            this->trans_ctx.gather(loc.a, desc_l, global_mat, this->trans_ctx.desc_g(loc.lead, loc.n));

            det_pending = true;
        }

        auto init_storage(const IT n, const IT kl, const IT ku) {
            loc.n = n;
            loc.kl = kl;
            loc.ku = ku;
            loc.lead = 2 * (loc.kl + loc.ku) + 1;
            loc.block = std::max(loc.n / std::max(IT{1}, this->ctx.n_rows - 1) + 1, std::max(loc.kl + loc.ku + 1, this->ctx.row_block(loc.n)));
            const IT bw = loc.kl + loc.ku;
            // Start from ScaLAPACK's own automatic choice (psgbdriver.f uses
            // NB >= 2*bw), then tune it below for the pivot bookkeeping of the
            // distributed band algorithm.
            loc.block = std::min(std::max(loc.block, 2 * bw), loc.n);
            // p?gbtrs feeds the pivot indices produced by p?gbtrf to SLASWP. When
            // the last active process owns fewer than bw columns, some levels of
            // the factorization leave those pivots untouched while the solve
            // still applies them (segfault / wrong solution, e.g. N=43,44 with
            // NB=6). Pick an NB whose tail owns at least bw columns; keep the
            // number of active processes within the grid.
            while(loc.block > bw + 1) {
                const IT next = loc.block - 1;
                const IT np = (loc.n - 1) / next + 1;
                if(np > this->ctx.n_rows) break;
                loc.block = next;
                if(loc.n - (np - 1) * loc.block >= bw) break;
            }
            while(loc.block < loc.n) {
                const IT np = (loc.n - 1) / loc.block + 1;
                if(loc.n - (np - 1) * loc.block >= bw) break;
                ++loc.block;
            }
            loc.lines = this->ctx.rows(loc.n, loc.block);
            loc.desc1d_a = {501, this->trans_ctx.context, loc.n, loc.block, 0, loc.lead, 0, 0, 0};

            // see: https://github.com/Reference-ScaLAPACK/scalapack/issues/117
            loc.a.resize(loc.lead * loc.lines + loc.ku);
            // No sentinel: indices left untouched by p?gbtrf are still read by
            // SLASWP in p?gbtrs, so an invalid value causes OOB swaps or wrong
            // solutions.
            loc.ipiv.resize(std::min(loc.n, loc.lines + bw));
        }

        using base_t::to_band;
        using base_t::to_full;

    public:
        explicit pgbsv(const IT rows = get_env<IT>().size())
            : base_t(rows) {}

        /**
         * @brief Computes the determinant of the factored band matrix.
         *
         * `p?gbtrf` uses partial pivoting and an implicit column reordering that
         * is not exposed through its interface, so the sign of the factorization
         * permutation cannot be recovered from the distributed factors alone.
         * The determinant is therefore accumulated from the input band storage
         * during `solve`, before the factorization overwrites it.
         *
         * The local result is combined across the process grid, and the final
         * determinant is returned on every process. The factorization must have
         * been computed by a successful call to `solve` beforehand.
         *
         * @return The determinant of the factored matrix, or zero if no valid
         *         factorization is available.
         */
        [[nodiscard]] auto det() const {
            if(!this->ctx.is_valid() || loc.n < 0 || (!det_ready && !det_pending)) return DT{};
            if(0 == loc.n) return DT{1};

            if(det_pending) {
                det_cache = 0 == this->ctx.rank ? serial_det(det_global.data(), loc.n, loc.kl, loc.ku) : DT{1};
                det_ready = true;
                det_pending = false;
            }

            return this->ctx.allreduce_product(det_cache);
        }

        /**
         * @brief Returns the sign of the determinant for real matrix data.
         *
         * @return `1` for a positive determinant, `-1` for a negative determinant and
         *         `0` for a vanishing determinant.
         */
        [[nodiscard]] auto sign_det() const
            requires floating_t<DT>
        {
            const auto determinant = det();
            return determinant > DT{0} ? 1 : (determinant < DT{0} ? -1 : 0);
        }

        class indexer {
            IT n, kl, ku;

        public:
            explicit indexer(const band_mat<DT, IT>& A)
                : n(A.n_rows)
                , kl(A.kl)
                , ku(A.ku) {}

            indexer(const IT N, const IT KL, const IT KU)
                : n(N)
                , kl(KL)
                , ku(KU) {}

            auto operator()(const IT i, const IT j) const {
                if(i < 0 || i >= n || j < 0 || j >= n) return IT{-1};
                if(i - j > kl || j - i > ku) return IT{-1};
                return 2 * ku + kl + i + 2 * j * (kl + ku);
            }
        };

        template<band_container_t AT, full_container_t BT> IT solve(AT&& A, BT&& B) { return solve(to_band(std::forward<AT>(A)), to_full(std::forward<BT>(B))); }
        template<band_container_t AT> IT solve(AT&& A, full_mat<DT, IT>&& B) { return solve(to_band(std::forward<AT>(A)), to_full(std::move(B))); }

        IT solve(band_mat<DT, IT>&& A, full_mat<DT, IT>&& B) override {
            if(!this->ctx.is_valid() || !this->trans_ctx.is_valid()) return 0;

            if(A.n_rows != A.n_cols || A.n_cols != B.n_rows) return -1;

            init_storage(A.n_cols, A.kl, A.ku);

            // pretend that A is a full matrix of size (2*(kl+ku)+1) x n
            // redistribute A to the process grid
            this->trans_ctx.scatter(
                full_mat<DT, IT>(loc.lead, loc.n, A.data, A.distributed),
                this->trans_ctx.desc_g(loc.lead, loc.n),
                loc.a,
                this->trans_ctx.desc_l(loc.lead, loc.n, loc.lead, loc.block, loc.lead)
            );

            // Preserve the pre-factorization band storage; the determinant is only
            // evaluated if det()/sign_det() is requested.
            compute_det();

            const IT laf = (loc.block + 6 * loc.kl + 13 * loc.ku) * (loc.kl + loc.ku);
            const IT lwork = std::max(B.n_cols * (loc.block + 2 * loc.kl + 4 * loc.ku), IT{1});
            loc.work.resize(laf + lwork);

            IT info{-1};
            // ReSharper disable CppCStyleCast
            if constexpr(std::is_same_v<DT, double>) {
                using E = double;
                detail::pdgbtrf(&loc.n, &loc.kl, &loc.ku, (E*)loc.a.data(), &this->ONE, loc.desc1d_a.data(), loc.ipiv.data(), (E*)loc.work.data(), &laf, (E*)(loc.work.data() + laf), &lwork, &info);
            }
            else if constexpr(std::is_same_v<DT, float>) {
                using E = float;
                detail::psgbtrf(&loc.n, &loc.kl, &loc.ku, (E*)loc.a.data(), &this->ONE, loc.desc1d_a.data(), loc.ipiv.data(), (E*)loc.work.data(), &laf, (E*)(loc.work.data() + laf), &lwork, &info);
            }
            else if constexpr(std::is_same_v<DT, complex16>) {
                using E = complex16;
                detail::pzgbtrf(&loc.n, &loc.kl, &loc.ku, (E*)loc.a.data(), &this->ONE, loc.desc1d_a.data(), loc.ipiv.data(), (E*)loc.work.data(), &laf, (E*)(loc.work.data() + laf), &lwork, &info);
            }
            else if constexpr(std::is_same_v<DT, complex8>) {
                using E = complex8;
                detail::pcgbtrf(&loc.n, &loc.kl, &loc.ku, (E*)loc.a.data(), &this->ONE, loc.desc1d_a.data(), loc.ipiv.data(), (E*)loc.work.data(), &laf, (E*)(loc.work.data() + laf), &lwork, &info);
            }
            // ReSharper restore CppCStyleCast

            if((info = this->trans_ctx.amx(info)) != 0) return info;

            return solve(std::move(B));
        }

        IT solve(full_mat<DT, IT>&& B) override {
            static constexpr char TRANS = 'N';

            if(B.n_rows != loc.n) return -1;

            if(!this->ctx.is_valid() || !this->trans_ctx.is_valid()) return 0;

            const auto lead_b = std::max(loc.block, loc.lines);

            loc.b.resize(lead_b * B.n_cols);

            const auto full_desc_b = this->ctx.desc_g(B.n_rows, B.n_cols);
            const auto local_desc_b = this->ctx.desc_l(B.n_rows, B.n_cols, loc.block, B.n_cols, lead_b);

            this->ctx.scatter(B, full_desc_b, loc.b, local_desc_b);

            const IT laf = (loc.block + 6 * loc.kl + 13 * loc.ku) * (loc.kl + loc.ku);
            const IT lwork = std::max(B.n_cols * (loc.block + 2 * loc.kl + 4 * loc.ku), IT{1});
            loc.work.resize(laf + lwork);

            desc<IT> desc1d_b{502, this->trans_ctx.context, loc.n, loc.block, 0, lead_b, 0, 0, 0};

            IT info{-1};
            // ReSharper disable CppCStyleCast
            if constexpr(std::is_same_v<DT, double>) {
                using E = double;
                detail::pdgbtrs(&TRANS, &loc.n, &loc.kl, &loc.ku, &B.n_cols, (E*)loc.a.data(), &this->ONE, loc.desc1d_a.data(), loc.ipiv.data(), (E*)loc.b.data(), &this->ONE, desc1d_b.data(), (E*)loc.work.data(), &laf, (E*)(loc.work.data() + laf), &lwork, &info);
            }
            else if constexpr(std::is_same_v<DT, float>) {
                using E = float;
                detail::psgbtrs(&TRANS, &loc.n, &loc.kl, &loc.ku, &B.n_cols, (E*)loc.a.data(), &this->ONE, loc.desc1d_a.data(), loc.ipiv.data(), (E*)loc.b.data(), &this->ONE, desc1d_b.data(), (E*)loc.work.data(), &laf, (E*)(loc.work.data() + laf), &lwork, &info);
            }
            else if constexpr(std::is_same_v<DT, complex16>) {
                using E = complex16;
                detail::pzgbtrs(&TRANS, &loc.n, &loc.kl, &loc.ku, &B.n_cols, (E*)loc.a.data(), &this->ONE, loc.desc1d_a.data(), loc.ipiv.data(), (E*)loc.b.data(), &this->ONE, desc1d_b.data(), (E*)loc.work.data(), &laf, (E*)(loc.work.data() + laf), &lwork, &info);
            }
            else if constexpr(std::is_same_v<DT, complex8>) {
                using E = complex8;
                detail::pcgbtrs(&TRANS, &loc.n, &loc.kl, &loc.ku, &B.n_cols, (E*)loc.a.data(), &this->ONE, loc.desc1d_a.data(), loc.ipiv.data(), (E*)loc.b.data(), &this->ONE, desc1d_b.data(), (E*)loc.work.data(), &laf, (E*)(loc.work.data() + laf), &lwork, &info);
            }
            // ReSharper restore CppCStyleCast

            if((info = this->trans_ctx.amx(info)) == 0) this->ctx.gather(loc.b, local_desc_b, B, full_desc_b);

            return info;
        }
    };

    template<index_t IT> using par_dgbsv = pgbsv<double, IT>;
    template<index_t IT> using par_sgbsv = pgbsv<float, IT>;
    template<index_t IT> using par_zgbsv = pgbsv<complex16, IT>;
    template<index_t IT> using par_cgbsv = pgbsv<complex8, IT>;
} // namespace ezp

//! @}
