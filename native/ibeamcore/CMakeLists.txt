include(../Module.cmake)
if(IBEAM_NATIVE_EMBEDDED)
    set(core_library_type OBJECT)
else()
    set(core_library_type STATIC)
endif()

add_library(ibeamcore ${core_library_type}
    src/sample.cpp src/isotopes.cpp src/pileup.cpp src/rebin.cpp src/simulator.cpp
    src/core/data.cpp src/core/parameter.cpp src/core/validation.cpp
    src/io/parser.cpp src/io/reader.cpp)
add_library(ibeamcore::core ALIAS ibeamcore)
ibeam_configure_module(ibeamcore)
