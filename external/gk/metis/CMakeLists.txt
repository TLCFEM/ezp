file(GLOB_RECURSE SRC_METIS *.c)

add_library(metis ${SRC_METIS})
set_target_properties(metis PROPERTIES C_STANDARD 99 C_STANDARD_REQUIRED ON)

target_include_directories(metis PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/../gklib
        ${CMAKE_CURRENT_SOURCE_DIR}/../include
)

target_compile_options(metis PRIVATE -w)

target_link_libraries(metis PRIVATE gklib)
