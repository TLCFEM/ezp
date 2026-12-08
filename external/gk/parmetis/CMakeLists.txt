file(GLOB_RECURSE SRC_PARMETIS *.c)

add_library(parmetis ${SRC_PARMETIS})
set_target_properties(parmetis PROPERTIES C_STANDARD 99 C_STANDARD_REQUIRED ON)

target_include_directories(parmetis PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/../gklib
        ${CMAKE_CURRENT_SOURCE_DIR}/../include
)

target_compile_options(parmetis PRIVATE -w)

target_link_libraries(parmetis PRIVATE metis MPI::MPI_C)
