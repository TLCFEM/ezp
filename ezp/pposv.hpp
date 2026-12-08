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
 * @class pposv
 * @brief Solver for general full symmetric positive definite matrices.
 *
 * It solves the system of linear equations `A * X = B` with
 * a full symmetric positive definite matrix `A`.
 * The matrix `A` is stored in a `N x N` block.
 * The matrix `B` is stored in a `N x NRHS` block.
 *
 * The example usage can be seen as follows.
 *
 * @include example.pposv.cpp
 *
 * @author tlc
 * @date 07/03/2025
 * @version 1.0.0
 * @file pposv.hpp
 * @{
 */

#pragma once

#include "abstract/full_solver.hpp"

namespace ezp {
    template<data_t DT, index_t IT, char UL = 'L', char ODER = 'R'> class pposv final : public detail::full_solver<DT, IT, ODER> {
        static constexpr char UPLO = UL;

        using base_t = detail::full_solver<DT, IT, ODER>;

    public:
        pposv()
            : base_t() {}

        pposv(const IT rows, const IT cols)
            : base_t(rows, cols) {}

        using base_t::solve;

        /**
         * @brief Computes the determinant from the stored Cholesky factorization.
         *
         * `p?potrf` factors the matrix as `A = U^T * U` or `A = L * L^T`. The
         * determinant is therefore the square of the product of the diagonal
         * entries of the triangular factor.
         *
         * @return The determinant of the factored matrix, or zero if no valid
         *         factorization is available.
         */
        [[nodiscard]] auto det() const {
            if(!this->ctx.is_valid() || this->loc.n < 0) return DT{};
            if(0 == this->loc.n) return DT{1};

            const auto local = this->ctx.local_diagonal_product(this->loc.a, this->loc.n, this->loc.block, this->loc.rows);
            const auto factor = this->ctx.allreduce_product(local);

            return factor * factor;
        }

        /**
         * @brief Returns the sign of the determinant for real matrix data.
         *
         * @return `1` for a positive determinant and `0` for a vanishing determinant.
         */
        [[nodiscard]] auto sign_det() const
            requires floating_t<DT>
        {
            const auto determinant = det();
            return determinant > DT{0} ? 1 : 0;
        }

        IT solve(full_mat<DT, IT>&& A, full_mat<DT, IT>&& B) override {
            if(!this->ctx.is_valid()) return 0;

            if(A.n_rows != A.n_cols || A.n_cols != B.n_rows) return -1;

            this->init_storage(A.n_rows);

            this->ctx.scatter(A, this->ctx.desc_g(A.n_rows, A.n_cols), this->loc.a, this->loc.desc_a);

            IT info{-1};
            // ReSharper disable CppCStyleCast
            if constexpr(std::is_same_v<DT, double>) {
                using E = double;
                detail::pdpotrf(&UPLO, &this->loc.n, (E*)this->loc.a.data(), &this->ONE, &this->ONE, this->loc.desc_a.data(), &info);
            }
            else if constexpr(std::is_same_v<DT, float>) {
                using E = float;
                detail::pspotrf(&UPLO, &this->loc.n, (E*)this->loc.a.data(), &this->ONE, &this->ONE, this->loc.desc_a.data(), &info);
            }
            else if constexpr(std::is_same_v<DT, complex16>) {
                using E = complex16;
                detail::pzpotrf(&UPLO, &this->loc.n, (E*)this->loc.a.data(), &this->ONE, &this->ONE, this->loc.desc_a.data(), &info);
            }
            else if constexpr(std::is_same_v<DT, complex8>) {
                using E = complex8;
                detail::pcpotrf(&UPLO, &this->loc.n, (E*)this->loc.a.data(), &this->ONE, &this->ONE, this->loc.desc_a.data(), &info);
            }
            // ReSharper restore CppCStyleCast

            if((info = this->ctx.amx(info)) != 0) return info;

            return solve(std::move(B));
        }

        IT solve(full_mat<DT, IT>&& B) override {
            if(B.n_rows != this->loc.n) return -1;

            if(!this->ctx.is_valid()) return 0;

            this->loc.b.resize(this->loc.rows * this->ctx.cols(B.n_cols, this->loc.block));

            const auto full_desc_b = this->ctx.desc_g(B.n_rows, B.n_cols);
            const auto loc_desc_b = this->ctx.desc_l(B.n_rows, B.n_cols, this->loc.block, this->loc.rows);

            this->ctx.scatter(B, full_desc_b, this->loc.b, loc_desc_b);

            IT info{-1};
            // ReSharper disable CppCStyleCast
            if constexpr(std::is_same_v<DT, double>) {
                using E = double;
                detail::pdpotrs(&UPLO, &this->loc.n, &B.n_cols, (E*)this->loc.a.data(), &this->ONE, &this->ONE, this->loc.desc_a.data(), (E*)this->loc.b.data(), &this->ONE, &this->ONE, loc_desc_b.data(), &info);
            }
            else if constexpr(std::is_same_v<DT, float>) {
                using E = float;
                detail::pspotrs(&UPLO, &this->loc.n, &B.n_cols, (E*)this->loc.a.data(), &this->ONE, &this->ONE, this->loc.desc_a.data(), (E*)this->loc.b.data(), &this->ONE, &this->ONE, loc_desc_b.data(), &info);
            }
            else if constexpr(std::is_same_v<DT, complex16>) {
                using E = complex16;
                detail::pzpotrs(&UPLO, &this->loc.n, &B.n_cols, (E*)this->loc.a.data(), &this->ONE, &this->ONE, this->loc.desc_a.data(), (E*)this->loc.b.data(), &this->ONE, &this->ONE, loc_desc_b.data(), &info);
            }
            else if constexpr(std::is_same_v<DT, complex8>) {
                using E = complex8;
                detail::pcpotrs(&UPLO, &this->loc.n, &B.n_cols, (E*)this->loc.a.data(), &this->ONE, &this->ONE, this->loc.desc_a.data(), (E*)this->loc.b.data(), &this->ONE, &this->ONE, loc_desc_b.data(), &info);
            }
            // ReSharper restore CppCStyleCast

            if((info = this->ctx.amx(info)) == 0) this->ctx.gather(this->loc.b, loc_desc_b, B, full_desc_b);

            return info;
        }
    };

    template<index_t IT, char UL = 'L', char ODER = 'R'> using par_dposv = pposv<double, IT, UL, ODER>;
    template<index_t IT, char UL = 'L', char ODER = 'R'> using par_sposv = pposv<float, IT, UL, ODER>;
    template<index_t IT, char UL = 'L', char ODER = 'R'> using par_zposv = pposv<complex16, IT, UL, ODER>;
    template<index_t IT, char UL = 'L', char ODER = 'R'> using par_cposv = pposv<complex8, IT, UL, ODER>;
    template<index_t IT, char UL = 'L'> using par_dposv_c = pposv<double, IT, UL, 'C'>;
    template<index_t IT, char UL = 'L'> using par_sposv_c = pposv<float, IT, UL, 'C'>;
    template<index_t IT, char UL = 'L'> using par_zposv_c = pposv<complex16, IT, UL, 'C'>;
    template<index_t IT, char UL = 'L'> using par_cposv_c = pposv<complex8, IT, UL, 'C'>;
    template<index_t IT, char ODER = 'R'> using par_dposv_u = pposv<double, IT, 'U', ODER>;
    template<index_t IT, char ODER = 'R'> using par_sposv_u = pposv<float, IT, 'U', ODER>;
    template<index_t IT, char ODER = 'R'> using par_zposv_u = pposv<complex16, IT, 'U', ODER>;
    template<index_t IT, char ODER = 'R'> using par_cposv_u = pposv<complex8, IT, 'U', ODER>;
    template<index_t IT> using par_dposv_uc = pposv<double, IT, 'U', 'C'>;
    template<index_t IT> using par_sposv_uc = pposv<float, IT, 'U', 'C'>;
    template<index_t IT> using par_zposv_uc = pposv<complex16, IT, 'U', 'C'>;
    template<index_t IT> using par_cposv_uc = pposv<complex8, IT, 'U', 'C'>;
} // namespace ezp

//! @}
