cmake_minimum_required(VERSION 3.24)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    project(iBeamSim VERSION 1.0.1 LANGUAGES CXX)
    include(CTest)
endif()

if(NOT TARGET ibeamcore)
    add_subdirectory(../ibeamcore ibeamcore)
endif()
include(../Module.cmake)

if(IBEAM_NATIVE_EMBEDDED)
    set(engine_library_type OBJECT)
else()
    set(engine_library_type STATIC)
endif()

find_package(Threads REQUIRED)
add_library(ibeamsim ${engine_library_type}
    src/engine.cpp src/kinematics.cpp src/cross_section.cpp src/r33.cpp src/stopping_power.cpp
    src/straggling.cpp src/published_stopping.cpp src/srim.cpp)
ibeam_configure_module(ibeamsim)
target_link_libraries(ibeamsim PUBLIC ibeamcore PRIVATE Threads::Threads ${CMAKE_DL_LIBS})

set(ibeamsim_physics_data "${CMAKE_BINARY_DIR}/physics_data")
target_compile_definitions(ibeamsim PRIVATE IBEAMSIM_BUILD_PHYSICS_DATA="${ibeamsim_physics_data}")
file(GLOB kkk_stopping RELATIVE "${CMAKE_CURRENT_SOURCE_DIR}/../../physics_data/stopping"
    "${CMAKE_CURRENT_SOURCE_DIR}/../../physics_data/stopping/KKKNS_*.dat")
set(stopping_sources)
foreach(table IN ITEMS CHU_CORR.DAT YANG_COEFF.DAT SCOEF.95A SCOEF.95B STOPH.DAT STOPHE.DAT ${kkk_stopping})
    set(source "${CMAKE_CURRENT_SOURCE_DIR}/../../physics_data/stopping/${table}")
    if(EXISTS "${source}")
        list(APPEND stopping_sources "${source}")
        configure_file("${source}" "${ibeamsim_physics_data}/stopping/${table}" COPYONLY)
        if(IBEAM_NATIVE_EMBEDDED)
            configure_file("${source}" "${CMAKE_BINARY_DIR}/bin/physics_data/stopping/${table}" COPYONLY)
            configure_file("${source}" "${CMAKE_BINARY_DIR}/lib/physics_data/stopping/${table}" COPYONLY)
        endif()
    endif()
endforeach()
set_property(TARGET ibeamsim PROPERTY IBEAMSIM_STOPPING_SOURCES "${stopping_sources}")
if(IBEAM_NATIVE_EMBEDDED AND stopping_sources)
    foreach(directory IN ITEMS "${CMAKE_INSTALL_BINDIR}" "${CMAKE_INSTALL_LIBDIR}")
        install(FILES ${stopping_sources} DESTINATION "${directory}/physics_data/stopping")
    endforeach()
    if(IBEAMLAB_BUILD_PYTHON)
        install(FILES ${stopping_sources} DESTINATION ibeamlab/physics_data/stopping)
    endif()
endif()

if(IBEAM_NATIVE_EMBEDDED)
    # iBeamLab embeds the object targets. Other consumers can link the complete
    # headless archive without bringing in the iBeamLab target.
    add_library(ibeamsim_headless STATIC EXCLUDE_FROM_ALL
        $<TARGET_OBJECTS:ibeamsim> $<TARGET_OBJECTS:ibeamcore>)
    target_compile_features(ibeamsim_headless PUBLIC cxx_std_20)
    target_include_directories(ibeamsim_headless PUBLIC
        $<TARGET_PROPERTY:ibeamsim,INTERFACE_INCLUDE_DIRECTORIES>
        $<TARGET_PROPERTY:ibeamcore,INTERFACE_INCLUDE_DIRECTORIES>)
    target_link_libraries(ibeamsim_headless PRIVATE Threads::Threads ${CMAKE_DL_LIBS})
    if(IBEAMLAB_SANITIZERS AND NOT MSVC)
        target_link_options(ibeamsim_headless PUBLIC -fsanitize=address,undefined)
    endif()
    add_library(ibeamsim::engine ALIAS ibeamsim_headless)
else()
    add_library(ibeamsim::engine ALIAS ibeamsim)
endif()

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR AND BUILD_TESTING)
    add_executable(ibeamsim_tests tests/ibeamsim.cpp)
    target_link_libraries(ibeamsim_tests PRIVATE ibeamsim::engine)
    add_test(NAME ibeamsim COMMAND ibeamsim_tests)
endif()

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    option(IBEAMSIM_BUILD_BENCHMARK "Build the native batch throughput benchmark" OFF)
    if(IBEAMSIM_BUILD_BENCHMARK)
        add_executable(ibeamsim_batch_benchmark benchmarks/batch.cpp)
        target_include_directories(ibeamsim_batch_benchmark PRIVATE tests)
        target_link_libraries(ibeamsim_batch_benchmark PRIVATE ibeamsim::engine)
    endif()
endif()
