set(EZP_TEST_SOURCES
    test.pdbsv.cpp
    test.pgbsv.cpp
    test.pgesv.cpp
    test.pgesvx.cpp
    test.ppbsv.cpp
    test.pposv.cpp
    test.pposvx.cpp
    test.pardiso.cpp
    test.sparse_csr.cpp)

if(EZP_ENABLE_MUMPS)
    list(APPEND EZP_TEST_SOURCES
        test.mumps.cpp
        benchmark.mumps.pardiso.cpp)
endif()

if(EZP_ENABLE_LIS)
    list(APPEND EZP_TEST_SOURCES test.lis.cpp)
endif()

foreach(TEST_SOURCE IN LISTS EZP_TEST_SOURCES)
    get_filename_component(TEST_NAME "${TEST_SOURCE}" NAME_WLE)
    ezp_add_executable(${TEST_NAME} "${CMAKE_CURRENT_SOURCE_DIR}/${TEST_SOURCE}")
endforeach()

ezp_add_executable(catch2
    ${EZP_TEST_SOURCES}
    "${PROJECT_SOURCE_DIR}/include/catch2/catchy.cpp")
target_compile_definitions(catch2 PRIVATE EZP_ENABLE_TEST)
target_include_directories(catch2 PRIVATE "${PROJECT_SOURCE_DIR}/include")
