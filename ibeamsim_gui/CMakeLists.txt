cmake_minimum_required(VERSION 3.24)
set(version_file "${CMAKE_CURRENT_SOURCE_DIR}/version.txt")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${version_file}")
file(STRINGS "${version_file}" ibeamsim_version LIMIT_COUNT 1)
project(iBeamSimGui VERSION "${ibeamsim_version}" LANGUAGES CXX)

find_package(Qt6 REQUIRED COMPONENTS Widgets Concurrent Network)
find_package(tomlplusplus 3.4 CONFIG QUIET)
if(NOT TARGET tomlplusplus::tomlplusplus)
    include(FetchContent)
    FetchContent_Declare(tomlplusplus GIT_REPOSITORY https://github.com/marzer/tomlplusplus.git
                         GIT_TAG v3.4.0 GIT_SHALLOW TRUE)
    FetchContent_MakeAvailable(tomlplusplus)
endif()

add_subdirectory(../native/ibeamsim engine)
find_package(Minion 2.0.1 CONFIG REQUIRED
    HINTS "${CMAKE_CURRENT_SOURCE_DIR}/../.dependencies/minion/2.0.1/Release")
find_package(Threads REQUIRED)
include(../native/Module.cmake)
add_subdirectory(../native/ibeamfit fitting)
qt_add_executable(ibeamsim_app WIN32 main.cpp project.cpp views.cpp window.cpp fitting.cpp theme.cpp catalog.cpp sigmacalc.cpp
    about.cpp splash.cpp element_picker.cpp uncertainty.cpp uncertainty_report.cpp app.qrc)
set_target_properties(ibeamsim_app PROPERTIES AUTORCC ON)
if(WIN32)
    string(REPLACE "." "," ibeamsim_version_rc "${ibeamsim_version}")
    configure_file(app.rc.in app.rc @ONLY)
    target_sources(ibeamsim_app PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/app.rc")
endif()
set_target_properties(ibeamsim_app PROPERTIES OUTPUT_NAME iBeamSim)
target_compile_features(ibeamsim_app PRIVATE cxx_std_20)
target_compile_definitions(ibeamsim_app PRIVATE IBEAMSIM_APP_VERSION="${ibeamsim_version}")
target_link_libraries(ibeamsim_app PRIVATE Qt6::Widgets Qt6::Concurrent Qt6::Network
                                            ibeamsim::engine ibeamfit minion tomlplusplus::tomlplusplus)
get_target_property(minion_type minion TYPE)
if(WIN32 AND minion_type STREQUAL "SHARED_LIBRARY")
    add_custom_command(TARGET ibeamsim_app POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different "$<TARGET_FILE:minion>" "$<TARGET_FILE_DIR:ibeamsim_app>")
endif()
if(MSVC)
    target_compile_options(ibeamsim_app PRIVATE /utf-8 /permissive-)
    set(CMAKE_INSTALL_SYSTEM_RUNTIME_LIBS_SKIP TRUE)
    include(InstallRequiredSystemLibraries)
    if(CMAKE_INSTALL_SYSTEM_RUNTIME_LIBS)
        add_custom_command(TARGET ibeamsim_app POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                ${CMAKE_INSTALL_SYSTEM_RUNTIME_LIBS} "$<TARGET_FILE_DIR:ibeamsim_app>"
            VERBATIM)
    endif()
endif()
add_custom_command(TARGET ibeamsim_app POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "${CMAKE_CURRENT_SOURCE_DIR}/../isim/template.isim" "$<TARGET_FILE_DIR:ibeamsim_app>/template.isim")
add_custom_target(ibeamsim_documentation
    COMMAND ${CMAKE_COMMAND} -E make_directory "$<TARGET_FILE_DIR:ibeamsim_app>"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "${CMAKE_CURRENT_SOURCE_DIR}/../docs/ibeamsim/ibeamsim_docs.pdf"
            "$<TARGET_FILE_DIR:ibeamsim_app>/ibeamsim_docs.pdf"
    VERBATIM)
add_dependencies(ibeamsim_app ibeamsim_documentation)

get_target_property(stopping_sources ibeamsim IBEAMSIM_STOPPING_SOURCES)
if(stopping_sources)
    add_custom_target(ibeamsim_stopping_data
        COMMAND ${CMAKE_COMMAND} -E make_directory "$<TARGET_FILE_DIR:ibeamsim_app>/physics_data/stopping"
        COMMAND ${CMAKE_COMMAND} -E copy_if_different ${stopping_sources}
                "$<TARGET_FILE_DIR:ibeamsim_app>/physics_data/stopping"
        VERBATIM)
    add_dependencies(ibeamsim_app ibeamsim_stopping_data)
endif()

