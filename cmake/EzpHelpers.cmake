include_guard(GLOBAL)

# Configure an ezp-owned executable target.  These flags intentionally stay
# PRIVATE: they must never become part of the exported ezp interface.
function(ezp_configure_target target)
    set_target_properties(${target} PROPERTIES
        CXX_STANDARD 20
        CXX_STANDARD_REQUIRED ON
        CXX_EXTENSIONS OFF)

    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(${target} PRIVATE
            $<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-pedantic;-Wno-empty-body;-Wno-format>)
        if(EZP_WARNINGS_AS_ERRORS)
            target_compile_options(${target} PRIVATE
                $<$<COMPILE_LANGUAGE:CXX>:-Werror>)
        endif()
    elseif(CMAKE_CXX_COMPILER_ID MATCHES "Intel")
        target_compile_options(${target} PRIVATE -Rno-debug-disables-optimization)
        target_link_options(${target} PRIVATE -Rno-debug-disables-optimization)
    endif()

    if(EZP_ENABLE_COVERAGE)
        if(CMAKE_CXX_COMPILER_ID MATCHES "GNU")
            target_compile_options(${target} PRIVATE --coverage)
            target_link_options(${target} PRIVATE --coverage)
        elseif(CMAKE_CXX_COMPILER_ID MATCHES "Clang|Intel")
            target_compile_options(${target} PRIVATE
                -fprofile-instr-generate -fcoverage-mapping)
            target_link_options(${target} PRIVATE -fprofile-instr-generate)
        endif()
    endif()

    if(EZP_ENABLE_SANITIZERS)
        target_compile_options(${target} PRIVATE
            -fsanitize=address,leak,undefined -fno-omit-frame-pointer)
        target_link_options(${target} PRIVATE
            -fsanitize=address,leak,undefined -fno-omit-frame-pointer)
    endif()
endfunction()

function(ezp_set_output_directory target)
    set_target_properties(${target} PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
    foreach(config IN LISTS CMAKE_CONFIGURATION_TYPES)
        string(TOUPPER "${config}" config_upper)
        set_target_properties(${target} PROPERTIES
            RUNTIME_OUTPUT_DIRECTORY_${config_upper} "${CMAKE_BINARY_DIR}")
    endforeach()
endfunction()

function(ezp_add_executable target)
    add_executable(${target} ${ARGN})
    target_link_libraries(${target} PRIVATE ezp::ezp)
    ezp_configure_target(${target})
    ezp_set_output_directory(${target})
endfunction()
