cmake_minimum_required(VERSION 3.23)

project(parmetis C)

file(GLOB_RECURSE SRC_PARMETIS *.c)

add_library(parmetis STATIC ${SRC_PARMETIS})

target_include_directories(parmetis PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${CMAKE_CURRENT_SOURCE_DIR}/../gklib"
    "${CMAKE_CURRENT_SOURCE_DIR}/../include")
target_compile_features(parmetis PRIVATE c_std_99)
target_compile_options(parmetis PRIVATE -w)
target_link_libraries(parmetis PRIVATE metis MPI::MPI_C)
