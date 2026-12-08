include_guard(GLOBAL)

include(CMakeDependentOption)

# ---------------------------------------------------------------------------
# Backwards-compatible aliases
# ---------------------------------------------------------------------------

if(DEFINED EZP_ASAN AND NOT DEFINED EZP_ENABLE_SANITIZERS)
    set(EZP_ENABLE_SANITIZERS "${EZP_ASAN}" CACHE BOOL "Enable address/leak/undefined sanitizers." FORCE)
endif()

if(DEFINED EZP_STANDALONE AND NOT DEFINED EZP_BUILD_STANDALONE)
    set(EZP_BUILD_STANDALONE "${EZP_STANDALONE}" CACHE BOOL "Build the standalone solver executables." FORCE)
endif()

if(DEFINED EZP_BUILD_TESTS AND NOT DEFINED EZP_TEST)
    set(EZP_TEST "${EZP_BUILD_TESTS}" CACHE BOOL "Build the test suite." FORCE)
endif()

# ---------------------------------------------------------------------------
# Feature options
# ---------------------------------------------------------------------------

option(EZP_ENABLE_MUMPS "Build and enable the MUMPS sparse solver." ON)
option(EZP_ENABLE_LIS "Build and enable the Lis sparse solver." ON)
option(EZP_ENABLE_TBB "Use TBB for sparse-matrix sorting." OFF)

option(EZP_ENABLE_OPENMP "Use OpenMP whenever possible." ON)
cmake_dependent_option(EZP_ENABLE_OPENMP_MUMPS "Use OpenMP for MUMPS." ON "EZP_ENABLE_OPENMP;EZP_ENABLE_MUMPS" OFF)
cmake_dependent_option(EZP_ENABLE_OPENMP_LIS "Use OpenMP for LIS." ON "EZP_ENABLE_OPENMP;EZP_ENABLE_LIS" OFF)
cmake_dependent_option(EZP_ENABLE_OPENMP_GK "Use OpenMP for GKlib." ON "EZP_ENABLE_OPENMP;EZP_ENABLE_MUMPS" OFF)

option(EZP_USE_64BIT_INT "Use 64-bit integers for ezp, ScaLAPACK and Lis." OFF)
option(EZP_ADD_UNDERSCORE "Use lowercase with appended underscore subroutine names." ON)

option(EZP_USE_SYSTEM_LIBS "Use system ScaLAPACK/BLAS/LAPACK libraries." OFF)
set(EZP_LINALG_PROVIDER "AUTO" CACHE STRING "Linear algebra provider: AUTO, MKL, SYSTEM or BUNDLED.")
set_property(CACHE EZP_LINALG_PROVIDER PROPERTY STRINGS AUTO MKL SYSTEM BUNDLED)

set(EZP_MPI_VENDOR "AUTO" CACHE STRING "MPI vendor: AUTO, MPICH, OPENMPI, INTEL or CUSTOM.")
set_property(CACHE EZP_MPI_VENDOR PROPERTY STRINGS AUTO MPICH OPENMPI INTEL CUSTOM)

set(EZP_MKL_LINK "static" CACHE STRING "MKL link mode.")
set(EZP_MKL_THREADING "" CACHE STRING "MKL threading layer. Empty selects a compiler-appropriate default.")
set(EZP_MKL_ROOT "" CACHE PATH "Optional oneMKL installation prefix.")

# ---------------------------------------------------------------------------
# Build options
# ---------------------------------------------------------------------------

option(EZP_BUILD_EXAMPLES "Build the examples." "${PROJECT_IS_TOP_LEVEL}")
option(EZP_TEST "Build the test suite." OFF)
option(EZP_BUILD_STANDALONE "Build the standalone solver executables." OFF)
option(EZP_INSTALL "Generate installation and package-configuration rules." "${PROJECT_IS_TOP_LEVEL}")

option(EZP_WARNINGS_AS_ERRORS "Treat warnings in ezp-owned targets as errors." "${PROJECT_IS_TOP_LEVEL}")
option(EZP_ENABLE_COVERAGE "Instrument ezp-owned executables for code coverage." OFF)
option(EZP_ENABLE_SANITIZERS "Enable address/leak/undefined sanitizers for ezp-owned executables." OFF)

if(EZP_USE_SYSTEM_LIBS AND EZP_LINALG_PROVIDER STREQUAL "AUTO")
    set(EZP_LINALG_PROVIDER SYSTEM CACHE STRING "Linear algebra provider: AUTO, MKL, SYSTEM or BUNDLED." FORCE)
endif()

string(TOUPPER "${EZP_LINALG_PROVIDER}" EZP_LINALG_PROVIDER)
string(TOUPPER "${EZP_MPI_VENDOR}" EZP_MPI_VENDOR)

if(EZP_ENABLE_MUMPS)
    enable_language(Fortran)
endif()

mark_as_advanced(EZP_MPI_VENDOR EZP_MKL_LINK EZP_MKL_THREADING EZP_MKL_ROOT)
