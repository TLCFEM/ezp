file(GLOB_RECURSE SRC_GK *.c)
list(REMOVE_ITEM SRC_GK check_thread_storage.c)

add_library(gklib ${SRC_GK})

target_include_directories(gklib PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})

# not interested in any debugging related functions
# as some checks are very slow
# too slow even for debugging
target_compile_definitions(gklib PRIVATE NDEBUG)

include(CheckIncludeFile)
check_include_file(execinfo.h HAVE_EXECINFO_H)
if (HAVE_EXECINFO_H)
    target_compile_definitions(gklib PRIVATE HAVE_EXECINFO_H)
endif ()

include(CheckFunctionExists)
check_function_exists(getline HAVE_GETLINE)
if (HAVE_GETLINE)
    target_compile_definitions(gklib PRIVATE HAVE_GETLINE)
endif ()

if (MSVC)
    try_compile(HAVE_TLS ${CMAKE_CURRENT_BINARY_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/check_thread_storage.c)
    if (HAVE_TLS)
        target_compile_definitions(gklib PRIVATE "__thread=__declspec(thread)")
    else ()
        target_compile_definitions(gklib PRIVATE "__thread=")
    endif ()
endif ()

if (MSVC)
    target_compile_options(gklib PRIVATE /W0)
else ()
    target_compile_options(gklib PRIVATE -w)
endif ()

if (EZP_ENABLE_OPENMP_GK)
    find_package(OpenMP REQUIRED COMPONENTS C)
    target_compile_definitions(gklib PRIVATE __OPENMP__)
    target_link_libraries(gklib PRIVATE OpenMP::OpenMP_C)
endif ()
