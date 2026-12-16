#pragma once
#include <ibeamcore/spectrum.h>
#include <numeric>

namespace ibeamsim::test_fixture {
inline ibeamcore::Experiment copper(double thickness = 1) {
    ibeamcore::Experiment experiment;
    experiment.sample.layers = {{thickness, 0, 0, 0, {{"Cu", 1, {}}}}};
    ibeamcore::Measurement measurement;
    measurement.label = "RBS";
    measurement.beam = {"1H", 2974, 0};
    measurement.detector.calibrationOffset = -14.18;
    measurement.detector.calibrationLinear = 2.79223;
    measurement.detector.resolution = 20;
    measurement.detector.geometry = {0, 30, 150};
    measurement.acquisition.particlesSr = 1e12;
    experiment.setup.measurements = {measurement};
    return experiment;
}

inline double total(const ibeamcore::Counts &counts) {
    return std::accumulate(counts.begin(), counts.end(), 0.);
}

inline double centroid(const ibeamcore::Counts &counts, const ibeamcore::Detector &detector) {
    double weighted = 0;
    for (std::size_t i = 0; i < counts.size(); ++i)
        weighted += counts[i] * (detector.calibrationOffset +
                                 static_cast<double>(i) * detector.calibrationLinear);
    return weighted / total(counts);
}

} // namespace ibeamsim::test_fixture
