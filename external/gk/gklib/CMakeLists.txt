cmake_minimum_required(VERSION 3.23)

project(gklib C)

include(CheckIncludeFile)
include(CheckFunctionExists)

check_include_file(execinfo.h HAVE_EXECINFO_H)
check_function_exists(getline HAVE_GETLINE)

file(GLOB_RECURSE SRC_GK *.c)
list(REMOVE_ITEM SRC_GK check_thread_storage.c)

add_library(gklib STATIC ${SRC_GK})

target_include_directories(gklib PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_compile_features(gklib PRIVATE c_std_99)
target_compile_options(gklib PRIVATE -w)
target_compile_definitions(gklib PRIVATE NDEBUG)

if(HAVE_EXECINFO_H)
    target_compile_definitions(gklib PRIVATE HAVE_EXECINFO_H)
endif()

if(HAVE_GETLINE)
    target_compile_definitions(gklib PRIVATE HAVE_GETLINE)
endif()

if(MSVC)
    try_compile(HAVE_TLS ${CMAKE_BINARY_DIR} check_thread_storage.c)
    if(HAVE_TLS)
        target_compile_definitions(gklib PRIVATE "__thread=__declspec(thread)")
    else()
        target_compile_definitions(gklib PRIVATE "__thread=")
    endif()
endif()

if(EZP_ENABLE_OPENMP_GK)
    find_package(OpenMP REQUIRED COMPONENTS C)
    target_compile_definitions(gklib PRIVATE __OPENMP__)
    target_link_libraries(gklib PRIVATE OpenMP::OpenMP_C)
endif()
