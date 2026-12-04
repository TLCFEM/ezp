cmake_minimum_required(VERSION 3.21)

project(lis C)

set(CMAKE_C_STANDARD 11)

file(GLOB_RECURSE lis_src "*.c")

add_library(${PROJECT_NAME} STATIC ${lis_src})

target_include_directories(${PROJECT_NAME} PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)

# USE_MPI and _LONG__LONG change the public LIS ABI, so they must be visible to
# consumers that include lis.h.  The remaining switches only affect the
# implementation.  This build is real-valued, hence no USE_COMPLEX/_COMPLEX.
target_compile_definitions(${PROJECT_NAME} PUBLIC USE_MPI)

if (EZP_USE_64BIT_INT)
    target_compile_definitions(${PROJECT_NAME} PUBLIC _LONG__LONG)
endif ()

include(CheckIncludeFile)
check_include_file(complex.h HAVE_COMPLEX_H)
if (HAVE_COMPLEX_H)
    target_compile_definitions(${PROJECT_NAME} PRIVATE HAVE_COMPLEX_H)
endif ()
check_include_file(malloc.h HAVE_MALLOC_H)
if (HAVE_MALLOC_H)
    target_compile_definitions(${PROJECT_NAME} PRIVATE HAVE_MALLOC_H)
endif ()
check_include_file(quadmath.h HAVE_QUADMATH_H)
if (HAVE_QUADMATH_H)
    target_compile_definitions(${PROJECT_NAME} PRIVATE HAVE_QUADMATH_H)
endif ()

# The vendored LIS sources are not warning-clean.
target_compile_options(${PROJECT_NAME} PRIVATE -w)

target_link_libraries(${PROJECT_NAME} PUBLIC MPI::MPI_C)

if (EZP_ENABLE_OPENMP_LIS)
    find_package(OpenMP REQUIRED COMPONENTS C)
    target_link_libraries(${PROJECT_NAME} PUBLIC OpenMP::OpenMP_C)
endif ()
