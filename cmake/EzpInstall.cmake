include_guard(GLOBAL)

include(CMakePackageConfigHelpers)

# ---------------------------------------------------------------------------
# Headers
# ---------------------------------------------------------------------------

install(DIRECTORY "${PROJECT_SOURCE_DIR}/ezp"
    DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}")

# ezp/mumps.hpp refers to ../external/mumps/*.h, so preserve that layout.
install(DIRECTORY "${PROJECT_SOURCE_DIR}/external/mumps"
    DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/external"
    FILES_MATCHING PATTERN "*.h")

# ezp/lis.hpp includes <lis.h>.
install(DIRECTORY "${PROJECT_SOURCE_DIR}/external/lis/include/"
    DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}"
    FILES_MATCHING PATTERN "*.h")

if(EZP_BUNDLED_MPL)
    install(DIRECTORY "${PROJECT_SOURCE_DIR}/mpl/mpl"
        DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}")
endif()

# ---------------------------------------------------------------------------
# Targets
# ---------------------------------------------------------------------------

install(TARGETS ${EZP_EXPORT_TARGETS} EXPORT ezpTargets)

set(_ezp_archive_targets "")
if(EZP_ENABLE_MUMPS)
    list(APPEND _ezp_archive_targets gklib metis parmetis mumps)
endif()
if(EZP_ENABLE_LIS)
    list(APPEND _ezp_archive_targets lis)
endif()

if(_ezp_archive_targets)
    install(TARGETS ${_ezp_archive_targets}
        EXPORT ezpTargets
        ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}/ezp"
        RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}")
endif()

if(TARGET ezp_bundled_scalapack)
    install(FILES
        "${PROJECT_SOURCE_DIR}/libs/libscalapack-${EZP_BUNDLED_VENDOR}.a"
        "${PROJECT_SOURCE_DIR}/libs/liblapack.a"
        "${PROJECT_SOURCE_DIR}/libs/libblas.a"
        DESTINATION "${CMAKE_INSTALL_LIBDIR}/ezp")
endif()

install(EXPORT ezpTargets
    NAMESPACE ezp::
    DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/ezp")

# ---------------------------------------------------------------------------
# Package configuration
# ---------------------------------------------------------------------------

set(EZP_CONFIG_MPI_VERSION "3.1")
set(EZP_CONFIG_MPI_COMPONENTS "${EZP_MPI_COMPONENTS_STR}")
set(EZP_CONFIG_HAS_MKL "${EZP_HAS_MKL}")
set(EZP_CONFIG_MKL_INTERFACE "${MKL_INTERFACE}")
set(EZP_CONFIG_MKL_THREADING "${MKL_THREADING}")
set(EZP_CONFIG_MKL_LINK "${MKL_LINK}")
set(EZP_CONFIG_HAS_TBB "${EZP_HAS_TBB}")
set(EZP_CONFIG_NEEDS_OPENMP "${EZP_NEEDS_OPENMP}")
set(EZP_CONFIG_OPENMP_COMPONENTS "${EZP_OPENMP_COMPONENTS}")
set(EZP_CONFIG_BUNDLED_MPL "${EZP_BUNDLED_MPL}")
if(EZP_ENABLE_MUMPS OR EZP_LINALG_PROVIDER STREQUAL "BUNDLED")
    set(EZP_CONFIG_NEEDS_FORTRAN ON)
else()
    set(EZP_CONFIG_NEEDS_FORTRAN OFF)
endif()

if(EZP_LINALG_PROVIDER STREQUAL "SYSTEM")
    set(EZP_CONFIG_PROVIDER_SYSTEM ON)
else()
    set(EZP_CONFIG_PROVIDER_SYSTEM OFF)
endif()

if(EZP_LINALG_PROVIDER STREQUAL "BUNDLED")
    set(EZP_CONFIG_PROVIDER_BUNDLED ON)
else()
    set(EZP_CONFIG_PROVIDER_BUNDLED OFF)
endif()

if(DEFINED EZP_BUNDLED_VENDOR)
    set(EZP_CONFIG_BUNDLED_VENDOR "${EZP_BUNDLED_VENDOR}")
else()
    set(EZP_CONFIG_BUNDLED_VENDOR "")
endif()

configure_package_config_file(
    "${PROJECT_SOURCE_DIR}/cmake/ezpConfig.cmake.in"
    "${PROJECT_BINARY_DIR}/ezpConfig.cmake"
    INSTALL_DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/ezp")

write_basic_package_version_file(
    "${PROJECT_BINARY_DIR}/ezpConfigVersion.cmake"
    VERSION "${PROJECT_VERSION}"
    COMPATIBILITY SameMajorVersion)

install(FILES
    "${PROJECT_BINARY_DIR}/ezpConfig.cmake"
    "${PROJECT_BINARY_DIR}/ezpConfigVersion.cmake"
    DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/ezp")
