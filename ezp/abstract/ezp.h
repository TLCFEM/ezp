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

#include <complex>
#include <cstdint>

namespace ezp {
#ifdef EZP_INT64
    using int_t = std::int64_t;
#else
    using int_t = std::int32_t;
#endif

    using complex8 = std::complex<float>;
    using complex16 = std::complex<double>;
} // namespace ezp

// The integer width of the BLAS/LAPACK/ScaLAPACK ABI must match the MKL
// interface layer. MKL::MKL adds MKL_ILP64 to the compile options for the
// ilp64 interface, so a mismatch here means the wrong MKL was linked.
#if defined(EZP_MKL) && defined(EZP_INT64) && !defined(MKL_ILP64)
#error "EZP_INT64 requires the ILP64 MKL interface (MKL_ILP64)."
#endif
#if defined(EZP_MKL) && !defined(EZP_INT64) && defined(MKL_ILP64)
#error "MKL_ILP64 is defined but EZP_INT64 is not; the MKL and ezp integer widths must match."
#endif

namespace ezp::detail::abi {
#ifdef EZP_UNDERSCORE
#define EZP_APPEND_UNDERSCORE(name) name##_
#else
#define EZP_APPEND_UNDERSCORE(name) name
#endif

#define EZP(name) EZP_APPEND_UNDERSCORE(name)
#define EZP_DECL(ret, name, ...) extern "C" ret EZP(name)(__VA_ARGS__)

    EZP_DECL(int_t, numroc, const int_t* n, const int_t* nb, const int_t* iproc, const int_t* isrcproc, const int_t* nprocs);
    EZP_DECL(void, blacs_exit, const int_t* notDone);
    EZP_DECL(void, blacs_get, const int_t* ConTxt, const int_t* what, int_t* val);
    EZP_DECL(void, blacs_gridexit, const int_t* ConTxt);
    EZP_DECL(void, blacs_gridinfo, const int_t* ConTxt, int_t* nprow, int_t* npcol, int_t* myrow, int_t* mycol);
    EZP_DECL(void, blacs_gridinit, int_t* ConTxt, const char* layout, const int_t* nprow, const int_t* npcol);
    EZP_DECL(void, blacs_pinfo, int_t* mypnum, int_t* nprocs);
    EZP_DECL(void, descinit, int_t* desc, const int_t* m, const int_t* n, const int_t* mb, const int_t* nb, const int_t* irsrc, const int_t* icsrc, const int_t* ictxt, const int_t* lld, int_t* info);
    EZP_DECL(void, pcdbtrf, const int_t* n, const int_t* bwl, const int_t* bwu, complex8* a, const int_t* ja, const int_t* desca, complex8* af, const int_t* laf, complex8* work, const int_t* lwork, int_t* info);
    EZP_DECL(void, pcdbtrs, const char* trans, const int_t* n, const int_t* bwl, const int_t* bwu, const int_t* nrhs, complex8* a, const int_t* ja, const int_t* desca, complex8* b, const int_t* ib, const int_t* descb, complex8* af, const int_t* laf, complex8* work, const int_t* lwork, int_t* info);
    EZP_DECL(void, pcgbtrf, const int_t* n, const int_t* bwl, const int_t* bwu, complex8* a, const int_t* ja, const int_t* desca, int_t* ipiv, complex8* af, const int_t* laf, complex8* work, const int_t* lwork, int_t* info);
    EZP_DECL(void, pcgbtrs, const char* trans, const int_t* n, const int_t* bwl, const int_t* bwu, const int_t* nrhs, complex8* a, const int_t* ja, const int_t* desca, int_t* ipiv, complex8* b, const int_t* ib, const int_t* descb, complex8* af, const int_t* laf, complex8* work, const int_t* lwork, int_t* info);
    EZP_DECL(void, pcgemr2d, const int_t* m, const int_t* n, const complex8* a, const int_t* ia, const int_t* ja, const int_t* desca, complex8* b, const int_t* ib, const int_t* jb, const int_t* descb, const int_t* ictxt);
    EZP_DECL(void, pcgesvx, const char* fact, const char* trans, const int_t* n, const int_t* nrhs, complex8* a, const int_t* ia, const int_t* ja, const int_t* desca, complex8* af, const int_t* iaf, const int_t* jaf, const int_t* descaf, int_t* ipiv, char* equed, float* r, float* c, complex8* b, const int_t* ib, const int_t* jb, const int_t* descb, complex8* x, const int_t* ix, const int_t* jx, const int_t* descx, float* rcond, float* ferr, float* berr, complex8* work, const int_t* lwork, float* rwork, const int_t* lrwork, int_t* info);
    EZP_DECL(void, pcgetrf, const int_t* m, const int_t* n, complex8* a, const int_t* ia, const int_t* ja, const int_t* desca, int_t* ipiv, int_t* info);
    EZP_DECL(void, pcgetrs, const char* trans, const int_t* n, const int_t* nrhs, const complex8* a, const int_t* ia, const int_t* ja, const int_t* desca, const int_t* ipiv, complex8* b, const int_t* ib, const int_t* jb, const int_t* descb, int_t* info);
    EZP_DECL(void, pcpbtrf, const char* uplo, const int_t* n, const int_t* bw, complex8* a, const int_t* ja, const int_t* desca, complex8* af, const int_t* laf, complex8* work, const int_t* lwork, int_t* info);
    EZP_DECL(void, pcpbtrs, const char* uplo, const int_t* n, const int_t* bw, const int_t* nrhs, complex8* a, const int_t* ja, const int_t* desca, complex8* b, const int_t* ib, const int_t* descb, complex8* af, const int_t* laf, complex8* work, const int_t* lwork, int_t* info);
    EZP_DECL(void, pcposvx, const char* fact, const char* uplo, const int_t* n, const int_t* nrhs, complex8* a, const int_t* ia, const int_t* ja, const int_t* desca, complex8* af, const int_t* iaf, const int_t* jaf, const int_t* descaf, char* equed, float* sr, float* sc, complex8* b, const int_t* ib, const int_t* jb, const int_t* descb, complex8* x, const int_t* ix, const int_t* jx, const int_t* descx, float* rcond, float* ferr, float* berr, complex8* work, const int_t* lwork, float* rwork, const int_t* lrwork, int_t* info);
    EZP_DECL(void, pcpotrf, const char* uplo, const int_t* n, complex8* a, const int_t* ia, const int_t* ja, const int_t* desca, int_t* info);
    EZP_DECL(void, pcpotrs, const char* uplo, const int_t* n, const int_t* nrhs, const complex8* a, const int_t* ia, const int_t* ja, const int_t* desca, complex8* b, const int_t* ib, const int_t* jb, const int_t* descb, int_t* info);
    EZP_DECL(void, pddbtrf, const int_t* n, const int_t* bwl, const int_t* bwu, double* a, const int_t* ja, const int_t* desca, double* af, const int_t* laf, double* work, const int_t* lwork, int_t* info);
    EZP_DECL(void, pddbtrs, const char* trans, const int_t* n, const int_t* bwl, const int_t* bwu, const int_t* nrhs, double* a, const int_t* ja, const int_t* desca, double* b, const int_t* ib, const int_t* descb, double* af, const int_t* laf, double* work, const int_t* lwork, int_t* info);
    EZP_DECL(void, pdgbsv, const int_t* n, const int_t* bwl, const int_t* bwu, const int_t* nrhs, double* a, const int_t* ja, const int_t* desca, int_t* ipiv, double* b, const int_t* ib, const int_t* descb, double* work, const int_t* lwork, int_t* info);
    EZP_DECL(void, pdgbtrf, const int_t* n, const int_t* bwl, const int_t* bwu, double* a, const int_t* ja, const int_t* desca, int_t* ipiv, double* af, const int_t* laf, double* work, const int_t* lwork, int_t* info);
    EZP_DECL(void, pdgbtrs, const char* trans, const int_t* n, const int_t* bwl, const int_t* bwu, const int_t* nrhs, double* a, const int_t* ja, const int_t* desca, int_t* ipiv, double* b, const int_t* ib, const int_t* descb, double* af, const int_t* laf, double* work, const int_t* lwork, int_t* info);
    EZP_DECL(void, pdgemr2d, const int_t* m, const int_t* n, const double* a, const int_t* ia, const int_t* ja, const int_t* desca, double* b, const int_t* ib, const int_t* jb, const int_t* descb, const int_t* ictxt);
    EZP_DECL(void, pdgesv, const int_t* n, const int_t* nrhs, double* a, const int_t* ia, const int_t* ja, const int_t* desca, int_t* ipiv, double* b, const int_t* ib, const int_t* jb, const int_t* descb, int_t* info);
    EZP_DECL(void, pdgesvx, const char* fact, const char* trans, const int_t* n, const int_t* nrhs, double* a, const int_t* ia, const int_t* ja, const int_t* desca, double* af, const int_t* iaf, const int_t* jaf, const int_t* descaf, int_t* ipiv, char* equed, double* r, double* c, double* b, const int_t* ib, const int_t* jb, const int_t* descb, double* x, const int_t* ix, const int_t* jx, const int_t* descx, double* rcond, double* ferr, double* berr, double* work, const int_t* lwork, int_t* iwork, const int_t* liwork, int_t* info);
    EZP_DECL(void, pdgetrf, const int_t* m, const int_t* n, double* a, const int_t* ia, const int_t* ja, const int_t* desca, int_t* ipiv, int_t* info);
    EZP_DECL(void, pdgetrs, const char* trans, const int_t* n, const int_t* nrhs, const double* a, const int_t* ia, const int_t* ja, const int_t* desca, const int_t* ipiv, double* b, const int_t* ib, const int_t* jb, const int_t* descb, int_t* info);
    EZP_DECL(void, pdpbtrf, const char* uplo, const int_t* n, const int_t* bw, double* a, const int_t* ja, const int_t* desca, double* af, const int_t* laf, double* work, const int_t* lwork, int_t* info);
    EZP_DECL(void, pdpbtrs, const char* uplo, const int_t* n, const int_t* bw, const int_t* nrhs, double* a, const int_t* ja, const int_t* desca, double* b, const int_t* ib, const int_t* descb, double* af, const int_t* laf, double* work, const int_t* lwork, int_t* info);
    EZP_DECL(void, pdposv, const char* uplo, const int_t* n, const int_t* nrhs, double* a, const int_t* ia, const int_t* ja, const int_t* desca, double* b, const int_t* ib, const int_t* jb, const int_t* descb, int_t* info);
    EZP_DECL(void, pdposvx, const char* fact, const char* uplo, const int_t* n, const int_t* nrhs, double* a, const int_t* ia, const int_t* ja, const int_t* desca, double* af, const int_t* iaf, const int_t* jaf, const int_t* descaf, char* equed, double* sr, double* sc, double* b, const int_t* ib, const int_t* jb, const int_t* descb, double* x, const int_t* ix, const int_t* jx, const int_t* descx, double* rcond, double* ferr, double* berr, double* work, const int_t* lwork, int_t* iwork, const int_t* liwork, int_t* info);
    EZP_DECL(void, pdpotrf, const char* uplo, const int_t* n, double* a, const int_t* ia, const int_t* ja, const int_t* desca, int_t* info);
    EZP_DECL(void, pdpotrs, const char* uplo, const int_t* n, const int_t* nrhs, const double* a, const int_t* ia, const int_t* ja, const int_t* desca, double* b, const int_t* ib, const int_t* jb, const int_t* descb, int_t* info);
    EZP_DECL(void, psdbtrf, const int_t* n, const int_t* bwl, const int_t* bwu, float* a, const int_t* ja, const int_t* desca, float* af, const int_t* laf, float* work, const int_t* lwork, int_t* info);
    EZP_DECL(void, psdbtrs, const char* trans, const int_t* n, const int_t* bwl, const int_t* bwu, const int_t* nrhs, float* a, const int_t* ja, const int_t* desca, float* b, const int_t* ib, const int_t* descb, float* af, const int_t* laf, float* work, const int_t* lwork, int_t* info);
    EZP_DECL(void, psgbsv, const int_t* n, const int_t* bwl, const int_t* bwu, const int_t* nrhs, float* a, const int_t* ja, const int_t* desca, int_t* ipiv, float* b, const int_t* ib, const int_t* descb, float* work, const int_t* lwork, int_t* info);
    EZP_DECL(void, psgbtrf, const int_t* n, const int_t* bwl, const int_t* bwu, float* a, const int_t* ja, const int_t* desca, int_t* ipiv, float* af, const int_t* laf, float* work, const int_t* lwork, int_t* info);
    EZP_DECL(void, psgbtrs, const char* trans, const int_t* n, const int_t* bwl, const int_t* bwu, const int_t* nrhs, float* a, const int_t* ja, const int_t* desca, int_t* ipiv, float* b, const int_t* ib, const int_t* descb, float* af, const int_t* laf, float* work, const int_t* lwork, int_t* info);
    EZP_DECL(void, psgemr2d, const int_t* m, const int_t* n, const float* a, const int_t* ia, const int_t* ja, const int_t* desca, float* b, const int_t* ib, const int_t* jb, const int_t* descb, const int_t* ictxt);
    EZP_DECL(void, psgesv, const int_t* n, const int_t* nrhs, float* a, const int_t* ia, const int_t* ja, const int_t* desca, int_t* ipiv, float* b, const int_t* ib, const int_t* jb, const int_t* descb, int_t* info);
    EZP_DECL(void, psgesvx, const char* fact, const char* trans, const int_t* n, const int_t* nrhs, float* a, const int_t* ia, const int_t* ja, const int_t* desca, float* af, const int_t* iaf, const int_t* jaf, const int_t* descaf, int_t* ipiv, char* equed, float* r, float* c, float* b, const int_t* ib, const int_t* jb, const int_t* descb, float* x, const int_t* ix, const int_t* jx, const int_t* descx, float* rcond, float* ferr, float* berr, float* work, const int_t* lwork, int_t* iwork, const int_t* liwork, int_t* info);
    EZP_DECL(void, psgetrf, const int_t* m, const int_t* n, float* a, const int_t* ia, const int_t* ja, const int_t* desca, int_t* ipiv, int_t* info);
    EZP_DECL(void, psgetrs, const char* trans, const int_t* n, const int_t* nrhs, const float* a, const int_t* ia, const int_t* ja, const int_t* desca, const int_t* ipiv, float* b, const int_t* ib, const int_t* jb, const int_t* descb, int_t* info);
    EZP_DECL(void, pspbtrf, const char* uplo, const int_t* n, const int_t* bw, float* a, const int_t* ja, const int_t* desca, float* af, const int_t* laf, float* work, const int_t* lwork, int_t* info);
    EZP_DECL(void, pspbtrs, const char* uplo, const int_t* n, const int_t* bw, const int_t* nrhs, float* a, const int_t* ja, const int_t* desca, float* b, const int_t* ib, const int_t* descb, float* af, const int_t* laf, float* work, const int_t* lwork, int_t* info);
    EZP_DECL(void, psposv, const char* uplo, const int_t* n, const int_t* nrhs, float* a, const int_t* ia, const int_t* ja, const int_t* desca, float* b, const int_t* ib, const int_t* jb, const int_t* descb, int_t* info);
    EZP_DECL(void, psposvx, const char* fact, const char* uplo, const int_t* n, const int_t* nrhs, float* a, const int_t* ia, const int_t* ja, const int_t* desca, float* af, const int_t* iaf, const int_t* jaf, const int_t* descaf, char* equed, float* sr, float* sc, float* b, const int_t* ib, const int_t* jb, const int_t* descb, float* x, const int_t* ix, const int_t* jx, const int_t* descx, float* rcond, float* ferr, float* berr, float* work, const int_t* lwork, int_t* iwork, const int_t* liwork, int_t* info);
    EZP_DECL(void, pspotrf, const char* uplo, const int_t* n, float* a, const int_t* ia, const int_t* ja, const int_t* desca, int_t* info);
    EZP_DECL(void, pspotrs, const char* uplo, const int_t* n, const int_t* nrhs, const float* a, const int_t* ia, const int_t* ja, const int_t* desca, float* b, const int_t* ib, const int_t* jb, const int_t* descb, int_t* info);
    EZP_DECL(void, pzdbtrf, const int_t* n, const int_t* bwl, const int_t* bwu, complex16* a, const int_t* ja, const int_t* desca, complex16* af, const int_t* laf, complex16* work, const int_t* lwork, int_t* info);
    EZP_DECL(void, pzdbtrs, const char* trans, const int_t* n, const int_t* bwl, const int_t* bwu, const int_t* nrhs, complex16* a, const int_t* ja, const int_t* desca, complex16* b, const int_t* ib, const int_t* descb, complex16* af, const int_t* laf, complex16* work, const int_t* lwork, int_t* info);
    EZP_DECL(void, pzgbtrf, const int_t* n, const int_t* bwl, const int_t* bwu, complex16* a, const int_t* ja, const int_t* desca, int_t* ipiv, complex16* af, const int_t* laf, complex16* work, const int_t* lwork, int_t* info);
    EZP_DECL(void, pzgbtrs, const char* trans, const int_t* n, const int_t* bwl, const int_t* bwu, const int_t* nrhs, complex16* a, const int_t* ja, const int_t* desca, int_t* ipiv, complex16* b, const int_t* ib, const int_t* descb, complex16* af, const int_t* laf, complex16* work, const int_t* lwork, int_t* info);
    EZP_DECL(void, pzgemr2d, const int_t* m, const int_t* n, const complex16* a, const int_t* ia, const int_t* ja, const int_t* desca, complex16* b, const int_t* ib, const int_t* jb, const int_t* descb, const int_t* ictxt);
    EZP_DECL(void, pzgesvx, const char* fact, const char* trans, const int_t* n, const int_t* nrhs, complex16* a, const int_t* ia, const int_t* ja, const int_t* desca, complex16* af, const int_t* iaf, const int_t* jaf, const int_t* descaf, int_t* ipiv, char* equed, double* r, double* c, complex16* b, const int_t* ib, const int_t* jb, const int_t* descb, complex16* x, const int_t* ix, const int_t* jx, const int_t* descx, double* rcond, double* ferr, double* berr, complex16* work, const int_t* lwork, double* rwork, const int_t* lrwork, int_t* info);
    EZP_DECL(void, pzgetrf, const int_t* m, const int_t* n, complex16* a, const int_t* ia, const int_t* ja, const int_t* desca, int_t* ipiv, int_t* info);
    EZP_DECL(void, pzgetrs, const char* trans, const int_t* n, const int_t* nrhs, const complex16* a, const int_t* ia, const int_t* ja, const int_t* desca, const int_t* ipiv, complex16* b, const int_t* ib, const int_t* jb, const int_t* descb, int_t* info);
    EZP_DECL(void, pzpbtrf, const char* uplo, const int_t* n, const int_t* bw, complex16* a, const int_t* ja, const int_t* desca, complex16* af, const int_t* laf, complex16* work, const int_t* lwork, int_t* info);
    EZP_DECL(void, pzpbtrs, const char* uplo, const int_t* n, const int_t* bw, const int_t* nrhs, complex16* a, const int_t* ja, const int_t* desca, complex16* b, const int_t* ib, const int_t* descb, complex16* af, const int_t* laf, complex16* work, const int_t* lwork, int_t* info);
    EZP_DECL(void, pzposvx, const char* fact, const char* uplo, const int_t* n, const int_t* nrhs, complex16* a, const int_t* ia, const int_t* ja, const int_t* desca, complex16* af, const int_t* iaf, const int_t* jaf, const int_t* descaf, char* equed, double* sr, double* sc, complex16* b, const int_t* ib, const int_t* jb, const int_t* descb, complex16* x, const int_t* ix, const int_t* jx, const int_t* descx, double* rcond, double* ferr, double* berr, complex16* work, const int_t* lwork, double* rwork, const int_t* lrwork, int_t* info);
    EZP_DECL(void, pzpotrf, const char* uplo, const int_t* n, complex16* a, const int_t* ia, const int_t* ja, const int_t* desca, int_t* info);
    EZP_DECL(void, pzpotrs, const char* uplo, const int_t* n, const int_t* nrhs, const complex16* a, const int_t* ia, const int_t* ja, const int_t* desca, complex16* b, const int_t* ib, const int_t* jb, const int_t* descb, int_t* info);
    EZP_DECL(void, cgerv2d, const int_t* ConTxt, const int_t* m, const int_t* n, complex8* A, const int_t* lda, const int_t* rsrc, const int_t* csrc);
    EZP_DECL(void, cgesd2d, const int_t* ConTxt, const int_t* m, const int_t* n, complex8* A, const int_t* lda, const int_t* rdest, const int_t* cdest);
    EZP_DECL(void, dgerv2d, const int_t* ConTxt, const int_t* m, const int_t* n, double* A, const int_t* lda, const int_t* rsrc, const int_t* csrc);
    EZP_DECL(void, dgesd2d, const int_t* ConTxt, const int_t* m, const int_t* n, double* A, const int_t* lda, const int_t* rdest, const int_t* cdest);
    EZP_DECL(void, igamn2d, const int_t* ConTxt, const char* scope, const char* top, const int_t* m, const int_t* n, int_t* A, const int_t* lda, int_t* rA, int_t* cA, const int_t* ldia, const int_t* rdest, const int_t* cdest);
    EZP_DECL(void, igamx2d, const int_t* ConTxt, const char* scope, const char* top, const int_t* m, const int_t* n, int_t* A, const int_t* lda, int_t* rA, int_t* cA, const int_t* ldia, const int_t* rdest, const int_t* cdest);
    EZP_DECL(void, igebr2d, const int_t* ConTxt, const char* scope, const char* top, const int_t* m, const int_t* n, int_t* A, const int_t* lda, const int_t* rsrc, const int_t* csrc);
    EZP_DECL(void, pigemr2d, const int_t* m, const int_t* n, const int_t* a, const int_t* ia, const int_t* ja, const int_t* desca, int_t* b, const int_t* ib, const int_t* jb, const int_t* descb, const int_t* ictxt);
    EZP_DECL(void, sgerv2d, const int_t* ConTxt, const int_t* m, const int_t* n, float* A, const int_t* lda, const int_t* rsrc, const int_t* csrc);
    EZP_DECL(void, sgesd2d, const int_t* ConTxt, const int_t* m, const int_t* n, float* A, const int_t* lda, const int_t* rdest, const int_t* cdest);
    EZP_DECL(void, zgerv2d, const int_t* ConTxt, const int_t* m, const int_t* n, complex16* A, const int_t* lda, const int_t* rsrc, const int_t* csrc);
    EZP_DECL(void, zgesd2d, const int_t* ConTxt, const int_t* m, const int_t* n, complex16* A, const int_t* lda, const int_t* rdest, const int_t* cdest);

    extern "C" void cluster_sparse_solver(void*, const std::int32_t*, const std::int32_t*, const std::int32_t*, const std::int32_t*, const std::int32_t*, const void*, const std::int32_t*, const std::int32_t*, std::int32_t*, const std::int32_t*, std::int32_t*, const std::int32_t*, void*, void*, const std::int32_t*, std::int32_t*);
    extern "C" void cluster_sparse_solver_64(void*, const std::int64_t*, const std::int64_t*, const std::int64_t*, const std::int64_t*, const std::int64_t*, const void*, const std::int64_t*, const std::int64_t*, std::int64_t*, const std::int64_t*, std::int64_t*, const std::int64_t*, void*, void*, const std::int32_t*, std::int64_t*);
} // namespace ezp::detail::abi

namespace ezp::detail {
#define EZP_ALIAS(name) inline constexpr auto& name = abi::EZP(name)
#define EZP_ALIAS_RAW(name) inline constexpr auto& name = abi::name

    EZP_ALIAS(numroc);
    EZP_ALIAS(blacs_exit);
    EZP_ALIAS(blacs_get);
    EZP_ALIAS(blacs_gridexit);
    EZP_ALIAS(blacs_gridinfo);
    EZP_ALIAS(blacs_gridinit);
    EZP_ALIAS(blacs_pinfo);
    EZP_ALIAS(descinit);
    EZP_ALIAS(pcdbtrf);
    EZP_ALIAS(pcdbtrs);
    EZP_ALIAS(pcgbtrf);
    EZP_ALIAS(pcgbtrs);
    EZP_ALIAS(pcgemr2d);
    EZP_ALIAS(pcgesvx);
    EZP_ALIAS(pcgetrf);
    EZP_ALIAS(pcgetrs);
    EZP_ALIAS(pcpbtrf);
    EZP_ALIAS(pcpbtrs);
    EZP_ALIAS(pcposvx);
    EZP_ALIAS(pcpotrf);
    EZP_ALIAS(pcpotrs);
    EZP_ALIAS(pddbtrf);
    EZP_ALIAS(pddbtrs);
    EZP_ALIAS(pdgbsv);
    EZP_ALIAS(pdgbtrf);
    EZP_ALIAS(pdgbtrs);
    EZP_ALIAS(pdgemr2d);
    EZP_ALIAS(pdgesv);
    EZP_ALIAS(pdgesvx);
    EZP_ALIAS(pdgetrf);
    EZP_ALIAS(pdgetrs);
    EZP_ALIAS(pdpbtrf);
    EZP_ALIAS(pdpbtrs);
    EZP_ALIAS(pdposv);
    EZP_ALIAS(pdposvx);
    EZP_ALIAS(pdpotrf);
    EZP_ALIAS(pdpotrs);
    EZP_ALIAS(psdbtrf);
    EZP_ALIAS(psdbtrs);
    EZP_ALIAS(psgbsv);
    EZP_ALIAS(psgbtrf);
    EZP_ALIAS(psgbtrs);
    EZP_ALIAS(psgemr2d);
    EZP_ALIAS(psgesv);
    EZP_ALIAS(psgesvx);
    EZP_ALIAS(psgetrf);
    EZP_ALIAS(psgetrs);
    EZP_ALIAS(pspbtrf);
    EZP_ALIAS(pspbtrs);
    EZP_ALIAS(psposv);
    EZP_ALIAS(psposvx);
    EZP_ALIAS(pspotrf);
    EZP_ALIAS(pspotrs);
    EZP_ALIAS(pzdbtrf);
    EZP_ALIAS(pzdbtrs);
    EZP_ALIAS(pzgbtrf);
    EZP_ALIAS(pzgbtrs);
    EZP_ALIAS(pzgemr2d);
    EZP_ALIAS(pzgesvx);
    EZP_ALIAS(pzgetrf);
    EZP_ALIAS(pzgetrs);
    EZP_ALIAS(pzpbtrf);
    EZP_ALIAS(pzpbtrs);
    EZP_ALIAS(pzposvx);
    EZP_ALIAS(pzpotrf);
    EZP_ALIAS(pzpotrs);
    EZP_ALIAS(cgerv2d);
    EZP_ALIAS(cgesd2d);
    EZP_ALIAS(dgerv2d);
    EZP_ALIAS(dgesd2d);
    EZP_ALIAS(igamn2d);
    EZP_ALIAS(igamx2d);
    EZP_ALIAS(igebr2d);
    EZP_ALIAS(pigemr2d);
    EZP_ALIAS(sgerv2d);
    EZP_ALIAS(sgesd2d);
    EZP_ALIAS(zgerv2d);
    EZP_ALIAS(zgesd2d);
    EZP_ALIAS_RAW(cluster_sparse_solver);
    EZP_ALIAS_RAW(cluster_sparse_solver_64);

#undef EZP_ALIAS_RAW
#undef EZP_ALIAS
} // namespace ezp::detail

#undef EZP_DECL
#undef EZP
#undef EZP_APPEND_UNDERSCORE
