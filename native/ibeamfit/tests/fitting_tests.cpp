#include <cmath>
#include <ibeamfit/fit.h>
#include <iostream>
#include <stdexcept>

namespace {
void check(bool condition, const char *message) {
    if (!condition)
        throw std::runtime_error(message);
}
class Linear final : public ibeamcore::Predictor {
  public:
    std::vector<std::size_t> populations;
    void predict(std::span<const ibeamcore::Experiment> inputs,
                 std::span<ibeamcore::simulation::Result> outputs) override {
        populations.push_back(inputs.size());
        for (std::size_t i = 0; i < inputs.size(); ++i) {
            auto &out = outputs[i];
            out.spectra.resize(1);
            out.spectra[0].measurement = "RBS";
            out.spectra[0].counts.resize(4);
            for (std::size_t j = 0; j < 4; ++j)
                out.spectra[0].counts[j] = inputs[i].sample.layers[0].thickness * (j + 1);
        }
    }
};
ibeamfit::Problem problem() {
    ibeamfit::Problem p;
    p.initial_sample.layers = {{100, 0, 0, 0, {{"Si", .5, {}}, {"O", .5, {}}}}};
    p.data.setup.measurements = {{"RBS", {"H", 2000, 0}, {}, {}}};
    p.data.spectra = {{"RBS", {150, 300, 450, 600}, {}, {}, {}}};
    p.parameters = {{"thickness", ibeamcore::ParameterTarget{ibeamcore::LayerThickness{0}}, {10, 200}, {}}};
    return p;
}
} // namespace
int main() {
    try {
        auto backend = std::make_shared<Linear>();
        ibeamfit::Objective objective(problem(), backend);
        std::vector<double> rows{100, 150, 210}, costs(3);
        objective.evaluate_batch(rows, 3, costs);
        check(costs[1] == 0 && std::isinf(costs[2]), "invalid candidate handling");
        check(backend->populations == std::vector<std::size_t>{1, 2},
              "valid population compaction");
        auto best = objective.best_result();
        check(best.experiment.sample.layers[0].thickness == 150, "best sample");
        check(best.prediction.spectra[0].counts == problem().data.spectra[0].counts,
              "best prediction");
        check(best.evaluations == 4 && best.invalid == 1, "evaluation counters");
        check(objective.progress().spectra == 3, "spectrum counter excludes rejected candidates");
        auto mixed = problem();
        using ibeamfit::Loss;
        mixed.selections = {{"RBS", 1., {{0, 1, 2., Loss::Neyman}, {1, 2, .5, Loss::Mse},
                                          {2, 3, 1., Loss::Poisson}, {3, 4, .25, Loss::Gaussian}}}};
        ibeamfit::Objective mixedObjective(mixed, std::make_shared<Linear>());
        const auto mixedExpected = 2. * ibeamfit::loss_value(Loss::Neyman, 150., 100.) +
            .5 * ibeamfit::loss_value(Loss::Mse, 300., 200.) +
            ibeamfit::loss_value(Loss::Poisson, 450., 300.) +
            .25 * ibeamfit::loss_value(Loss::Gaussian, 600., 400.);
        check(std::abs(mixedObjective.best_result().cost-mixedExpected)<1e-10, "per-region losses and weights");
        auto p = problem();
        p.parameters.clear();
        p.compositions = {{0, {"Si", "O"}, {{.2, .7}, {.3, .8}}, "mix"}};
        ibeamfit::Objective composition(p, std::make_shared<Linear>());
        const std::vector<double> endpoint{1};
        auto decoded = composition.decode(endpoint);
        check(std::abs(decoded.sample.layers[0].species[0].concentration - .7) < 1e-12,
              "bounded composition");
        objective.request_stop();
        check(objective.best_result().status == "cancelled", "best retained on cancellation");
        if (ibeamfit::arrde_available()) {
            ibeamfit::Objective optimize(problem(), std::make_shared<Linear>());
            auto result = ibeamfit::fit(optimize, {400, 16, 42, true});
            check(result.cost < 1e-3 && result.evaluations <= 400, "ARRDE recovery/budget");
            for (const auto algorithm : ibeamfit::optimizer_algorithms()) {
                ibeamfit::Options options;
                options.algorithm = algorithm;
                options.max_evaluations = 250;
                options.settings = ibeamfit::optimizer_defaults(algorithm);
                ibeamfit::Objective candidate(problem(), std::make_shared<Linear>());
                const auto fitted = ibeamfit::fit(candidate, options);
                if (!fitted.feasible() || fitted.evaluations <= 1 || fitted.evaluations > options.max_evaluations)
                    throw std::runtime_error(std::string(algorithm) + " failed the optimizer dispatch/budget check");
            }
        }
        std::cout << "Native fitting checks passed\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
