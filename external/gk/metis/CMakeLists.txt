file(GLOB_RECURSE SRC_METIS *.c)

add_library(metis ${SRC_METIS})

target_include_directories(metis PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/../gklib
        ${CMAKE_CURRENT_SOURCE_DIR}/../include
)

if (MSVC)
    target_compile_options(metis PRIVATE /W0)
else ()
    target_compile_options(metis PRIVATE -w)
endif ()

target_link_libraries(metis PRIVATE gklib)
