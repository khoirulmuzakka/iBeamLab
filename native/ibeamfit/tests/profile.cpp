#include <ibeamfit/fit.h>
#include <ibeamfit/profile/discretization.h>
#include <iostream>
#include <stdexcept>

void check(bool value) {
    if (!value)
        throw std::runtime_error("profile regression failed");
}
int main() {
    try {
        ibeamfit::profile::Function f{ibeamfit::profile::FunctionKind::Polynomial, {1, -1}};
        check(std::abs(f.evaluate(25, 0, 100) - .75) < 1e-12);
        check(f.evaluate(-1, 0, 100) == 0);
        ibeamfit::profile::Function erf{ibeamfit::profile::FunctionKind::ErfPolynomial, {.5, .2, .4, .1, .3}};
        check(std::abs(erf.evaluate(.4, 0, 1) - .56) < 1e-12);
        ibeamfit::profile::Model m;
        ibeamcore::Layer reference;
        reference.thickness = 100;
        reference.species = {{"Si", .5, {}}, {"O", .5, {}}};
        m.layers.push_back({reference,
                            {f, {ibeamfit::profile::FunctionKind::Polynomial, {0, 1}}},
                            2,
                            ibeamfit::profile::Spacing::Linear});
        ibeamfit::profile::Discretizer grid(m);
        ibeamcore::Sample sample;
        grid.apply(m, sample);
        check(sample.layers.size() == 2 && sample.layers[0].thickness == 50);
        check(std::abs(sample.layers[0].species[0].concentration - .75) < 1e-12);
        check(std::abs(sample.layers[1].species[0].concentration - .25) < 1e-12);
        auto ptr = sample.layers.data();
        auto species = sample.layers[0].species.data();
        m.layers[0].reference.thickness = 200;
        grid.apply(m, sample);
        check(sample.layers.data() == ptr && sample.layers[0].species.data() == species &&
              sample.layers[0].thickness == 100);
        m.layers[0].spacing = ibeamfit::profile::Spacing::Logarithmic;
        bool rejected = false;
        try {
            grid.apply(m, sample);
        } catch (const std::invalid_argument &) {
            rejected = true;
        }
        check(rejected);
        ibeamfit::profile::Discretizer logarithmic(m);
        logarithmic.apply(m, sample);
        check(std::abs(sample.layers[0].thickness + sample.layers[1].thickness - 200) < 1e-12);
        check(ibeamfit::loss_value(ibeamfit::Loss::Neyman, 2, 4) == 2);
        check(ibeamfit::loss_value(ibeamfit::Loss::DataChiSquare, 2, 4) == 4. / 3);
        check(ibeamfit::loss_value(ibeamfit::Loss::Mse, 2, 4) == 4);
        std::cout << "profile evaluation, discretization, storage reuse and loss checks passed\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
