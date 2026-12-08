cmake_minimum_required(VERSION 3.23)

project(ezp
    VERSION 0.1.0
    DESCRIPTION "Header-only C++20 wrappers around distributed linear solvers"
    HOMEPAGE_URL "https://github.com/TLCFEM/ezp"
    LANGUAGES C CXX)

if(NOT CMAKE_SYSTEM_NAME MATCHES "Linux")
    message(FATAL_ERROR "Only Linux is supported.")
endif()

list(APPEND CMAKE_MODULE_PATH "${PROJECT_SOURCE_DIR}/cmake")

include(GNUInstallDirs)

if(PROJECT_IS_TOP_LEVEL AND NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE RelWithDebInfo CACHE STRING "Build type." FORCE)
    set_property(CACHE CMAKE_BUILD_TYPE PROPERTY STRINGS
        Debug Release RelWithDebInfo MinSizeRel)
endif()

include(EzpOptions)
include(EzpHelpers)
include(EzpDependencies)
include(EzpTargets)

if(EZP_BUILD_EXAMPLES)
    add_subdirectory(examples)
endif()

if(EZP_TEST)
    add_subdirectory(tests)
endif()

if(EZP_BUILD_STANDALONE)
    add_subdirectory(standalone)
endif()

if(EZP_INSTALL)
    include(EzpInstall)
endif()
