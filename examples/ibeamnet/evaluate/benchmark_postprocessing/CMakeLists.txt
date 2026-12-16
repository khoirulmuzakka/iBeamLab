cmake_minimum_required(VERSION 3.24)
project(ibeamnet_postprocessing_benchmark LANGUAGES CXX)
get_filename_component(IBEAMLAB_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../../.." ABSOLUTE)
add_executable(postprocessing_benchmark main.cpp)
target_compile_features(postprocessing_benchmark PRIVATE cxx_std_20)
target_compile_definitions(postprocessing_benchmark PRIVATE IBEAMLAB_SHARED)
target_include_directories(postprocessing_benchmark PRIVATE "${IBEAMLAB_ROOT}/native/ibeamcore/include" "${IBEAMLAB_ROOT}/native/ibeamsim/include" "${IBEAMLAB_ROOT}/native/ibeamai/include" "${IBEAMLAB_ROOT}/native/ibeamfit/include")
target_link_libraries(postprocessing_benchmark PRIVATE "${IBEAMLAB_ROOT}/build/cuda/Release/lib/ibeamlab.lib")
if(MSVC)
  target_compile_options(postprocessing_benchmark PRIVATE /O2 /W4)
endif()
add_executable(inference_benchmark inference.cpp)
target_compile_features(inference_benchmark PRIVATE cxx_std_20)
target_compile_definitions(inference_benchmark PRIVATE IBEAMLAB_SHARED)
target_include_directories(inference_benchmark PRIVATE
  "${IBEAMLAB_ROOT}/native/ibeamcore/include"
  "${IBEAMLAB_ROOT}/native/ibeamai/include"
  "${IBEAMLAB_ROOT}/native/external/simnra/include")
target_link_libraries(inference_benchmark PRIVATE "${IBEAMLAB_ROOT}/build/cuda/Release/lib/ibeamlab.lib")
if(MSVC)
  target_compile_options(inference_benchmark PRIVATE /O2 /W4)
endif()
foreach(runtime ibeamlab minion onnxruntime onnxruntime_providers_shared onnxruntime_providers_cuda)
  add_custom_command(TARGET inference_benchmark POST_BUILD
    COMMAND "${CMAKE_COMMAND}" -E copy_if_different
      "${IBEAMLAB_ROOT}/build/cuda/Release/bin/${runtime}.dll"
      "$<TARGET_FILE_DIR:inference_benchmark>")
endforeach()
add_executable(graph_benchmark graph.cpp "${IBEAMLAB_ROOT}/native/ibeamai/src/inference/session.cpp")
target_compile_features(graph_benchmark PRIVATE cxx_std_20)
target_compile_definitions(graph_benchmark PRIVATE IBEAMLAB_SHARED IBEAMLAB_HAS_CUDA NOMINMAX)
target_include_directories(graph_benchmark PRIVATE "${IBEAMLAB_ROOT}/native/ibeamcore/include" "${IBEAMLAB_ROOT}/native/ibeamsim/include" "${IBEAMLAB_ROOT}/native/ibeamai/include" "${IBEAMLAB_ROOT}/native/ibeamfit/include" "${IBEAMLAB_ROOT}/native/ibeamai/src/inference"
  "${IBEAMLAB_ROOT}/.dependencies/onnxruntime/1.25.1/cuda/buildTransitive/native/include")
target_link_libraries(graph_benchmark PRIVATE "${IBEAMLAB_ROOT}/build/cuda/Release/lib/ibeamlab.lib"
  "${IBEAMLAB_ROOT}/.dependencies/onnxruntime/1.25.1/cuda/runtimes/win-x64/native/onnxruntime.lib")
if(MSVC)
  target_compile_options(graph_benchmark PRIVATE /O2 /W4)
endif()
