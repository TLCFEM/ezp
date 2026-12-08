include_guard(GLOBAL)

# ---------------------------------------------------------------------------
# Common public interface
# ---------------------------------------------------------------------------

add_library(ezp_common INTERFACE)
add_library(ezp::common ALIAS ezp_common)

target_compile_features(ezp_common INTERFACE cxx_std_20)
target_include_directories(ezp_common INTERFACE
    $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)

set(EZP_PUBLIC_DEFINITIONS
    $<$<COMPILE_LANGUAGE:CXX>:MPICH_SKIP_MPICXX;OMPI_SKIP_MPICXX>)
if(EZP_ADD_UNDERSCORE)
    list(APPEND EZP_PUBLIC_DEFINITIONS EZP_UNDERSCORE)
endif()
if(EZP_USE_64BIT_INT)
    list(APPEND EZP_PUBLIC_DEFINITIONS EZP_INT64)
endif()
if(EZP_ENABLE_MUMPS)
    list(APPEND EZP_PUBLIC_DEFINITIONS EZP_HAS_MUMPS)
    if(EZP_USE_64BIT_INT)
        # Keep the public MUMPS_INT ABI in sync with the library.
        list(APPEND EZP_PUBLIC_DEFINITIONS MUMPS_INTSIZE64)
    endif()
endif()
if(EZP_ENABLE_LIS)
    list(APPEND EZP_PUBLIC_DEFINITIONS EZP_HAS_LIS)
endif()
if(EZP_HAS_MKL)
    list(APPEND EZP_PUBLIC_DEFINITIONS EZP_MKL)
endif()
if(EZP_HAS_TBB)
    list(APPEND EZP_PUBLIC_DEFINITIONS EZP_TBB)
endif()
target_compile_definitions(ezp_common INTERFACE ${EZP_PUBLIC_DEFINITIONS})

target_link_libraries(ezp_common INTERFACE MPI::MPI_C mpl::mpl)
if(EZP_HAS_TBB)
    target_link_libraries(ezp_common INTERFACE TBB::tbb)
endif()

# ---------------------------------------------------------------------------
# Dense component
# ---------------------------------------------------------------------------

add_library(ezp_dense INTERFACE)
add_library(ezp::dense ALIAS ezp_dense)
target_link_libraries(ezp_dense INTERFACE ezp_common ezp_scalapack)

# ---------------------------------------------------------------------------
# Sparse components
# ---------------------------------------------------------------------------

add_library(ezp_mumps INTERFACE)
add_library(ezp::mumps ALIAS ezp_mumps)
if(EZP_ENABLE_MUMPS)
    target_link_libraries(ezp_mumps INTERFACE mumps ezp_fortran_runtime)
endif()

add_library(ezp_lis INTERFACE)
add_library(ezp::lis ALIAS ezp_lis)
target_include_directories(ezp_lis INTERFACE
    $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/external/lis/include>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)
if(EZP_ENABLE_LIS)
    target_link_libraries(ezp_lis INTERFACE lis)
endif()

add_library(ezp_pardiso INTERFACE)
add_library(ezp::pardiso ALIAS ezp_pardiso)
if(EZP_HAS_MKL)
    target_link_libraries(ezp_pardiso INTERFACE ${EZP_MKL_SPARSE_TARGET})
endif()

add_library(ezp_sparse INTERFACE)
add_library(ezp::sparse ALIAS ezp_sparse)
target_link_libraries(ezp_sparse INTERFACE ezp_common ezp_mumps ezp_lis)
if(EZP_HAS_MKL)
    target_link_libraries(ezp_sparse INTERFACE ezp_pardiso)
endif()

# ---------------------------------------------------------------------------
# Umbrella
# ---------------------------------------------------------------------------

add_library(ezp INTERFACE)
add_library(ezp::ezp ALIAS ezp)
target_link_libraries(ezp INTERFACE ezp_dense ezp_sparse)

set_target_properties(ezp_common PROPERTIES EXPORT_NAME common)
set_target_properties(ezp_dense PROPERTIES EXPORT_NAME dense)
set_target_properties(ezp_mumps PROPERTIES EXPORT_NAME mumps)
set_target_properties(ezp_lis PROPERTIES EXPORT_NAME lis)
set_target_properties(ezp_pardiso PROPERTIES EXPORT_NAME pardiso)
set_target_properties(ezp_sparse PROPERTIES EXPORT_NAME sparse)
set_target_properties(ezp PROPERTIES EXPORT_NAME ezp)
set_target_properties(ezp_scalapack PROPERTIES EXPORT_NAME scalapack)

set(EZP_EXPORT_TARGETS
    ezp
    ezp_common
    ezp_dense
    ezp_mumps
    ezp_lis
    ezp_pardiso
    ezp_sparse
    ezp_scalapack)
