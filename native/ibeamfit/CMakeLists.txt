add_library(ibeamfit OBJECT
    src/analysis/executor.cpp src/analysis/plan.cpp src/analysis/predictor.cpp
    src/fitting/constraints.cpp src/fitting/loss.cpp src/fitting/objective.cpp
    src/fitting/optimizer.cpp src/fitting/parameterization.cpp src/fitting/predictor.cpp
    src/io/results.cpp src/profile/discretization.cpp src/profile/functions.cpp src/profile/model.cpp)
ibeam_configure_module(ibeamfit)
target_link_libraries(ibeamfit PUBLIC ibeamcore PRIVATE minion Threads::Threads)
