cmake_minimum_required(VERSION 3.23)

project(metis C)

file(GLOB_RECURSE SRC_METIS *.c)

add_library(metis STATIC ${SRC_METIS})

target_include_directories(metis PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${CMAKE_CURRENT_SOURCE_DIR}/../gklib"
    "${CMAKE_CURRENT_SOURCE_DIR}/../include")
target_compile_features(metis PRIVATE c_std_99)
target_compile_options(metis PRIVATE -w)
target_link_libraries(metis PRIVATE gklib)
