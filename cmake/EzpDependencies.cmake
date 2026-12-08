include_guard(GLOBAL)

# ---------------------------------------------------------------------------
# MPI
# ---------------------------------------------------------------------------

set(EZP_MPI_COMPONENTS C CXX)
if(EZP_ENABLE_MUMPS)
    list(APPEND EZP_MPI_COMPONENTS Fortran)
endif()
find_package(MPI 3.1 REQUIRED COMPONENTS ${EZP_MPI_COMPONENTS})
string(REPLACE ";" " " EZP_MPI_COMPONENTS_STR "${EZP_MPI_COMPONENTS}")

# ---------------------------------------------------------------------------
# Fortran runtime
# ---------------------------------------------------------------------------

# IMPORTED_LINK_INTERFACE_LANGUAGES only supplements the implicit link
# libraries in the directory that enabled the language.  A consumer that adds
# ezp as a subdirectory may enable Fortran only inside the ezp subtree, so add
# the runtime explicitly to the public interface.
function(ezp_enable_fortran_runtime)
    if(TARGET ezp_fortran_runtime)
        return()
    endif()
    add_library(ezp_fortran_runtime INTERFACE IMPORTED)
    set_target_properties(ezp_fortran_runtime PROPERTIES
        INTERFACE_LINK_DIRECTORIES "${CMAKE_Fortran_IMPLICIT_LINK_DIRECTORIES}"
        INTERFACE_LINK_LIBRARIES "${CMAKE_Fortran_IMPLICIT_LINK_LIBRARIES}")
endfunction()

if(CMAKE_Fortran_COMPILER_LOADED)
    ezp_enable_fortran_runtime()
endif()

# ---------------------------------------------------------------------------
# mpl
# ---------------------------------------------------------------------------

find_package(mpl CONFIG QUIET)
set(EZP_BUNDLED_MPL OFF)
if(NOT TARGET mpl::mpl)
    if(EXISTS "${PROJECT_SOURCE_DIR}/mpl/mpl/mpl.hpp")
        set(EZP_BUNDLED_MPL ON)
        add_library(ezp_mpl INTERFACE IMPORTED)
        set_target_properties(ezp_mpl PROPERTIES
            INTERFACE_INCLUDE_DIRECTORIES "${PROJECT_SOURCE_DIR}/mpl"
            INTERFACE_COMPILE_FEATURES "cxx_std_17"
            INTERFACE_LINK_LIBRARIES "MPI::MPI_CXX")
        add_library(mpl::mpl ALIAS ezp_mpl)
    else()
        message(FATAL_ERROR
            "The mpl submodule is not available. "
            "Run `git submodule update --init --recursive` or provide an installed mpl package.")
    endif()
endif()

# ---------------------------------------------------------------------------
# oneMKL
# ---------------------------------------------------------------------------

if(EZP_USE_64BIT_INT)
    set(_ezp_mkl_interface ilp64)
else()
    set(_ezp_mkl_interface lp64)
endif()

if(DEFINED MKL_INTERFACE AND NOT "${MKL_INTERFACE}" STREQUAL "${_ezp_mkl_interface}")
    message(WARNING
        "MKL_INTERFACE=${MKL_INTERFACE} conflicts with "
        "EZP_USE_64BIT_INT=${EZP_USE_64BIT_INT}; using ${_ezp_mkl_interface}.")
endif()
set(MKL_INTERFACE "${_ezp_mkl_interface}" CACHE STRING "MKL integer interface." FORCE)

if(EZP_MKL_THREADING)
    set(MKL_THREADING "${EZP_MKL_THREADING}" CACHE STRING "MKL threading layer." FORCE)
elseif(NOT MKL_THREADING)
    if(CMAKE_CXX_COMPILER_ID MATCHES "Intel")
        set(_ezp_mkl_threading intel_thread)
    else()
        set(_ezp_mkl_threading gnu_thread)
    endif()
    set(MKL_THREADING "${_ezp_mkl_threading}" CACHE STRING "MKL threading layer." FORCE)
endif()

set(MKL_LINK "${EZP_MKL_LINK}" CACHE STRING "MKL link mode." FORCE)

set(_ezp_mkl_hints "")
if(EZP_MKL_ROOT)
    list(APPEND _ezp_mkl_hints "${EZP_MKL_ROOT}")
endif()
if(DEFINED ENV{MKLROOT})
    list(APPEND _ezp_mkl_hints "$ENV{MKLROOT}")
endif()
# Historically oneAPI was picked up without sourcing setvars.sh.
if(EXISTS "/opt/intel/oneapi/mkl/latest")
    list(APPEND _ezp_mkl_hints "/opt/intel/oneapi/mkl/latest")
endif()

find_package(MKL CONFIG QUIET HINTS ${_ezp_mkl_hints})
set(EZP_HAS_MKL OFF)
if(TARGET MKL::MKL_SCALAPACK)
    set(EZP_HAS_MKL ON)
    set(EZP_MKL_DENSE_TARGET MKL::MKL_SCALAPACK)
    if(TARGET MKL::MKL)
        set(EZP_MKL_SPARSE_TARGET MKL::MKL)
    else()
        set(EZP_MKL_SPARSE_TARGET MKL::MKL_SCALAPACK)
    endif()
    message(STATUS "Using oneMKL with ${MKL_INTERFACE}/${MKL_THREADING}.")
elseif(EZP_LINALG_PROVIDER STREQUAL "MKL")
    message(FATAL_ERROR "EZP_LINALG_PROVIDER=MKL was requested but oneMKL was not found.")
endif()

# ---------------------------------------------------------------------------
# Linear algebra provider
# ---------------------------------------------------------------------------

if(EZP_LINALG_PROVIDER STREQUAL "AUTO")
    if(EZP_HAS_MKL)
        set(EZP_LINALG_PROVIDER MKL)
    elseif(EZP_USE_SYSTEM_LIBS)
        set(EZP_LINALG_PROVIDER SYSTEM)
    else()
        set(EZP_LINALG_PROVIDER BUNDLED)
    endif()
    set(EZP_LINALG_PROVIDER "${EZP_LINALG_PROVIDER}" CACHE STRING
        "Linear algebra provider: AUTO, MKL, SYSTEM or BUNDLED." FORCE)
endif()

function(ezp_detect_mpi_vendor out_var)
    if(NOT EZP_MPI_VENDOR STREQUAL "AUTO")
        string(TOLOWER "${EZP_MPI_VENDOR}" _vendor)
        set(${out_var} "${_vendor}" PARENT_SCOPE)
        return()
    endif()

    set(_vendor "")
    if(DEFINED MPI_C_LIBRARY_VERSION_STRING)
        string(TOLOWER "${MPI_C_LIBRARY_VERSION_STRING}" _version)
        if(_version MATCHES "open mpi")
            set(_vendor openmpi)
        elseif(_version MATCHES "mpich")
            set(_vendor mpich)
        elseif(_version MATCHES "intel")
            set(_vendor intel)
        endif()
    endif()

    # MPI wrappers do not always expose a useful library version string.  Use
    # the implementation-specific tools next to mpiexec when available.
    if(NOT _vendor AND MPIEXEC_EXECUTABLE)
        get_filename_component(_mpi_bindir "${MPIEXEC_EXECUTABLE}" DIRECTORY)
        if(EXISTS "${_mpi_bindir}/mpichversion")
            set(_vendor mpich)
        elseif(EXISTS "${_mpi_bindir}/ompi_info")
            set(_vendor openmpi)
        elseif(EXISTS "${_mpi_bindir}/impi_info")
            set(_vendor intel)
        endif()
    endif()

    if(NOT _vendor AND MPIEXEC_EXECUTABLE)
        execute_process(
            COMMAND "${MPIEXEC_EXECUTABLE}" --version
            OUTPUT_VARIABLE _mpi_version
            ERROR_VARIABLE _mpi_version_error
            RESULT_VARIABLE _mpi_version_result)
        string(TOLOWER "${_mpi_version} ${_mpi_version_error}" _mpi_version)
        if(_mpi_version MATCHES "open mpi")
            set(_vendor openmpi)
        elseif(_mpi_version MATCHES "intel")
            set(_vendor intel)
        elseif(_mpi_version MATCHES "mpich|hydra")
            set(_vendor mpich)
        endif()
    endif()

    if(NOT _vendor)
        string(TOLOWER "${MPI_C_COMPILER} ${MPIEXEC_EXECUTABLE}" _mpi_paths)
        if(_mpi_paths MATCHES "mpich")
            set(_vendor mpich)
        elseif(_mpi_paths MATCHES "openmpi")
            set(_vendor openmpi)
        elseif(_mpi_paths MATCHES "intel|impi")
            set(_vendor intel)
        endif()
    endif()

    if(NOT _vendor)
        message(FATAL_ERROR
            "Unable to detect the MPI vendor. Set -DEZP_MPI_VENDOR to "
            "MPICH, OPENMPI or a supported value.")
    endif()

    set(EZP_MPI_VENDOR "${_vendor}" CACHE STRING
        "MPI vendor: AUTO, MPICH, OPENMPI, INTEL or CUSTOM." FORCE)
    message(STATUS "Detected MPI vendor: ${_vendor}")
    set(${out_var} "${_vendor}" PARENT_SCOPE)
endfunction()

function(ezp_create_bundled_linalg)
    if(EZP_USE_64BIT_INT)
        message(FATAL_ERROR
            "The bundled ScaLAPACK/BLAS/LAPACK archives use 32-bit integers and "
            "cannot be used with EZP_USE_64BIT_INT=ON. Use oneMKL or system "
            "ILP64 libraries instead.")
    endif()

    ezp_detect_mpi_vendor(vendor)
    if(NOT vendor MATCHES "^(mpich|openmpi)$")
        message(FATAL_ERROR
            "Prebuilt ScaLAPACK libraries are only available for MPICH and OpenMPI; "
            "detected '${vendor}'. Use MKL or system libraries instead.")
    endif()

    set(_libdir "${PROJECT_SOURCE_DIR}/libs")
    if(NOT EXISTS "${_libdir}/libscalapack-${vendor}.a")
        message(FATAL_ERROR "Missing bundled library: ${_libdir}/libscalapack-${vendor}.a")
    endif()

    add_library(ezp_bundled_blas STATIC IMPORTED)
    set_target_properties(ezp_bundled_blas PROPERTIES
        IMPORTED_LOCATION "${_libdir}/libblas.a"
        IMPORTED_LINK_INTERFACE_LANGUAGES "Fortran")

    add_library(ezp_bundled_lapack STATIC IMPORTED)
    set_target_properties(ezp_bundled_lapack PROPERTIES
        IMPORTED_LOCATION "${_libdir}/liblapack.a"
        IMPORTED_LINK_INTERFACE_LANGUAGES "Fortran"
        INTERFACE_LINK_LIBRARIES "ezp_bundled_blas")

    add_library(ezp_bundled_scalapack STATIC IMPORTED)
    set_target_properties(ezp_bundled_scalapack PROPERTIES
        IMPORTED_LOCATION "${_libdir}/libscalapack-${vendor}.a"
        IMPORTED_LINK_INTERFACE_LANGUAGES "Fortran"
        INTERFACE_LINK_LIBRARIES "ezp_bundled_lapack")

    set(EZP_BUNDLED_VENDOR "${vendor}" PARENT_SCOPE)
endfunction()

function(ezp_create_system_linalg)
    find_package(BLAS REQUIRED)
    find_package(LAPACK REQUIRED)
    find_library(EZP_SCALAPACK_LIBRARY
        NAMES scalapack scalapack-openmpi scalapack-mpich
        REQUIRED)
    add_library(ezp_scalapack_system INTERFACE IMPORTED)
    set_target_properties(ezp_scalapack_system PROPERTIES
        INTERFACE_LINK_LIBRARIES
            "${EZP_SCALAPACK_LIBRARY};BLAS::BLAS;LAPACK::LAPACK")
endfunction()

add_library(ezp_scalapack INTERFACE)
add_library(ezp::scalapack ALIAS ezp_scalapack)

if(EZP_LINALG_PROVIDER STREQUAL "MKL")
    target_link_libraries(ezp_scalapack INTERFACE ${EZP_MKL_DENSE_TARGET})
elseif(EZP_LINALG_PROVIDER STREQUAL "SYSTEM")
    ezp_create_system_linalg()
    target_link_libraries(ezp_scalapack INTERFACE ezp_scalapack_system)
elseif(EZP_LINALG_PROVIDER STREQUAL "BUNDLED")
    # The bundled archives contain Fortran objects.  CMake only adds the
    # Fortran runtime to the link line when the Fortran language is enabled.
    # enable_language() must run in directory scope, not inside a function.
    if(NOT CMAKE_Fortran_COMPILER_LOADED)
        enable_language(Fortran)
    endif()
    ezp_enable_fortran_runtime()
    ezp_create_bundled_linalg()
    target_link_libraries(ezp_scalapack INTERFACE
        ezp_bundled_scalapack ezp_fortran_runtime)
else()
    message(FATAL_ERROR
        "Unknown EZP_LINALG_PROVIDER='${EZP_LINALG_PROVIDER}'. "
        "Expected AUTO, MKL, SYSTEM or BUNDLED.")
endif()

# ---------------------------------------------------------------------------
# TBB
# ---------------------------------------------------------------------------

set(EZP_HAS_TBB OFF)
if(EZP_ENABLE_TBB)
    find_package(TBB CONFIG REQUIRED COMPONENTS tbb)
    set(EZP_HAS_TBB ON)
endif()

# ---------------------------------------------------------------------------
# OpenMP
# ---------------------------------------------------------------------------

set(EZP_NEEDS_OPENMP OFF)
set(EZP_OPENMP_COMPONENTS "")
if(EZP_ENABLE_OPENMP_MUMPS OR EZP_ENABLE_OPENMP_LIS OR EZP_ENABLE_OPENMP_GK)
    set(_ezp_omp_components C)
    if(EZP_ENABLE_OPENMP_MUMPS AND EZP_ENABLE_MUMPS)
        list(APPEND _ezp_omp_components Fortran)
    endif()
    find_package(OpenMP REQUIRED COMPONENTS ${_ezp_omp_components})
    set(EZP_NEEDS_OPENMP ON)
    string(REPLACE ";" " " EZP_OPENMP_COMPONENTS "${_ezp_omp_components}")
endif()

# ---------------------------------------------------------------------------
# Vendored solvers
# ---------------------------------------------------------------------------

if(EZP_ENABLE_LIS)
    add_subdirectory(external/lis EXCLUDE_FROM_ALL)
    if(TARGET lis)
        set_target_properties(lis PROPERTIES EXPORT_NAME lis_impl)
    endif()
endif()

if(EZP_ENABLE_MUMPS)
    add_subdirectory(external/gk EXCLUDE_FROM_ALL)
    add_subdirectory(external/mumps EXCLUDE_FROM_ALL)
    foreach(target IN ITEMS gklib metis parmetis)
        if(TARGET ${target})
            set_target_properties(${target} PROPERTIES EXPORT_NAME ${target})
        endif()
    endforeach()
    if(TARGET mumps)
        set_target_properties(mumps PROPERTIES EXPORT_NAME mumps_impl)
    endif()
endif()
