file(GLOB_RECURSE SRC_PARMETIS *.c)

add_library(parmetis ${SRC_PARMETIS})

target_include_directories(parmetis PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/../gklib
        ${CMAKE_CURRENT_SOURCE_DIR}/../include
)

if (MSVC)
    target_compile_options(parmetis PRIVATE /W0)
else ()
    target_compile_options(parmetis PRIVATE -w)
endif ()

target_link_libraries(parmetis PRIVATE metis MPI::MPI_C)
