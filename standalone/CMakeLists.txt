set(EZP_STANDALONE_SOURCES
    solver.pdbsv.cpp
    solver.pgbsv.cpp
    solver.pgesv.cpp
    solver.pgesvx.cpp
    solver.ppbsv.cpp
    solver.pposv.cpp
    solver.pposvx.cpp
    solver.pardiso.cpp
    runner.cpp
    runner.pardiso.cpp)

if(EZP_ENABLE_MUMPS)
    list(APPEND EZP_STANDALONE_SOURCES
        solver.mumps.cpp
        runner.mumps.cpp)
endif()

if(EZP_ENABLE_LIS)
    list(APPEND EZP_STANDALONE_SOURCES
        solver.lis.cpp
        runner.lis.cpp)
endif()

set(EZP_STANDALONE_TARGETS "")
foreach(STANDALONE_SOURCE IN LISTS EZP_STANDALONE_SOURCES)
    get_filename_component(STANDALONE_NAME "${STANDALONE_SOURCE}" NAME_WLE)
    ezp_add_executable(${STANDALONE_NAME} "${CMAKE_CURRENT_SOURCE_DIR}/${STANDALONE_SOURCE}")
    list(APPEND EZP_STANDALONE_TARGETS ${STANDALONE_NAME})
endforeach()

if(EZP_INSTALL)
    install(TARGETS ${EZP_STANDALONE_TARGETS}
        RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}")
endif()
