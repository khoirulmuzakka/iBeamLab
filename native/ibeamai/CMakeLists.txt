add_library(ibeamai OBJECT
    src/datasets/dataset.cpp src/generation/generator.cpp
    src/inference/models.cpp src/inference/options.cpp src/inference/session.cpp
    src/model/metadata.cpp src/model/package.cpp src/processing/transforms.cpp)
ibeam_configure_module(ibeamai)
target_include_directories(ibeamai PRIVATE ../ibeamcore/src)
target_link_libraries(ibeamai PUBLIC ibeamcore PRIVATE ONNXRuntime::Runtime)
