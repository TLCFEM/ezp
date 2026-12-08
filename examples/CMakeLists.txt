set(EZP_EXAMPLES
    example.pdbsv.cpp
    example.pgbsv.cpp
    example.pgesv.cpp
    example.pgesvx.cpp
    example.ppbsv.cpp
    example.pposv.cpp
    example.pposvx.cpp
    example.pardiso.cpp
    example.pardiso.coo.cpp
    example.pardiso.distributed.cpp)

if(EZP_ENABLE_MUMPS)
    list(APPEND EZP_EXAMPLES
        example.mumps.cpp
        example.mumps.distributed.cpp)
endif()

if(EZP_ENABLE_LIS)
    list(APPEND EZP_EXAMPLES example.lis.cpp)
endif()

foreach(EXAMPLE IN LISTS EZP_EXAMPLES)
    get_filename_component(EXAMPLE_NAME "${EXAMPLE}" NAME_WLE)
    ezp_add_executable(${EXAMPLE_NAME} "${CMAKE_CURRENT_SOURCE_DIR}/${EXAMPLE}")
endforeach()
