file(GLOB_RECURSE lis_src "*.c")

add_library(lis STATIC ${lis_src})
set_target_properties(lis PROPERTIES C_STANDARD 11 C_STANDARD_REQUIRED ON)

target_include_directories(lis PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)

# USE_MPI and _LONG__LONG change the public LIS ABI, so they must be visible to
# consumers that include lis.h.  The remaining switches only affect the
# implementation.  This build is real-valued, hence no USE_COMPLEX/_COMPLEX.
target_compile_definitions(lis PUBLIC USE_MPI)
if (EZP_USE_64BIT_INT)
    target_compile_definitions(lis PUBLIC _LONG__LONG)
endif ()

include(CheckIncludeFile)
check_include_file(complex.h HAVE_COMPLEX_H)
if (HAVE_COMPLEX_H)
    target_compile_definitions(lis PRIVATE HAVE_COMPLEX_H)
endif ()
check_include_file(malloc.h HAVE_MALLOC_H)
if (HAVE_MALLOC_H)
    target_compile_definitions(lis PRIVATE HAVE_MALLOC_H)
endif ()
check_include_file(quadmath.h HAVE_QUADMATH_H)
if (HAVE_QUADMATH_H)
    target_compile_definitions(lis PRIVATE HAVE_QUADMATH_H)
endif ()

# the vendored LIS sources are not warning-clean
if (MSVC)
    target_compile_options(lis PRIVATE /W0)
else ()
    target_compile_options(lis PRIVATE -w)
endif ()

target_link_libraries(lis PRIVATE MPI::MPI_C)

if (EZP_ENABLE_OPENMP_LIS)
    find_package(OpenMP REQUIRED COMPONENTS C)
    target_link_libraries(lis PRIVATE OpenMP::OpenMP_C)
endif ()
