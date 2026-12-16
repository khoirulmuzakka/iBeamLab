#include <fstream>
#include <cstdlib>
#include <ibeamai/generation/generator.h>
#include <ibeamai/inference/models.h>
#include <ibeamai/model/metadata.h>
#include <ibeamcore/processing/pileup.h>
#include <ibeamcore/processing/rebin.h>
#include <ibeamai/processing/transforms.h>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>

void require(bool condition, const char *message) {
    if (!condition)
        throw std::runtime_error(message);
}
void near(double a, double b, double tolerance = 1e-6) {
    require(std::abs(a - b) <= tolerance * std::max(1., std::abs(b)), "numerical mismatch");
}
template <class F> void rejects(F f) {
    bool rejected = false;
    try {
        f();
    } catch (const std::exception &) {
        rejected = true;
    }
    require(rejected, "expected rejection");
}
ibeamcore::Experiment experiment() {
    ibeamcore::Experiment x;
    ibeamcore::Layer l;
    l.thickness = 100;
    l.species = {{"Si", .5, {}}, {"O", .5, {}}};
    x.sample.layers = {l};
    ibeamcore::Measurement m;
    m.label = "RBS";
    m.beam = {"H", 2000, 0};
    m.acquisition = {1000, 10, 8};
    x.setup.measurements = {m};
    x.validate();
    return x;
}
struct Temporary {
    std::filesystem::path path;
    Temporary() {
        for (;;) {
            path = std::filesystem::temp_directory_path() /
                   ("ibeamlab-test-" + std::to_string(std::random_device{}()));
            if (std::filesystem::create_directory(path))
                break;
        }
    }
    ~Temporary() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
};
void processing_tests() {
    std::vector<float> tensor{50, 100};
    ibeamai::model::TensorPipeline scalers{ibeamai::model::MinMaxScale{{0}, {100}}, ibeamai::model::StandardScale{{.5}, {.5}},
                                  ibeamai::model::MultiplyScale{{2}}};
    ibeamai::processing::apply_preprocessing(tensor, scalers);
    near(tensor[0], 0);
    near(tensor[1], 2);
    ibeamai::model::TransformPipeline reversible{{ibeamai::model::Log1p{}, ibeamai::model::StandardScale{{1}, {2}}}};
    ibeamai::processing::TransformPlan encode(reversible, 2);
    reversible.direction = ibeamai::model::TransformDirection::Inverse;
    ibeamai::processing::TransformPlan decode(reversible, 2);
    reversible.steps.clear(); // Plans own their coefficients independently of metadata lifetime.
    ibeamcore::Counts roundtrip{3, 17};
    encode.apply(roundtrip);
    decode.apply(roundtrip);
    near(roundtrip[0], 3);
    near(roundtrip[1], 17);
    ibeamai::processing::register_custom_transform(
        "test.add", 1, [](std::span<float> values, const ibeamai::model::CustomParameters &parameters) {
            for (auto &value : values)
                value += static_cast<float>(parameters.at("offset")[0]);
        });
    ibeamai::processing::apply_preprocessing(tensor,
                                    {ibeamai::model::CustomTransform{"test.add", 1, {{"offset", {3}}}}});
    near(tensor[0], 3);
    near(tensor[1], 5);
    rejects([&] {
        ibeamai::processing::require_supported_transforms({ibeamai::model::CustomTransform{"missing", 1, {}}});
    });
    rejects([&] { ibeamai::processing::apply_preprocessing(tensor, {ibeamai::model::StandardScale{{0}, {0}}}); });
    ibeamai::model::SpectraSchema schema{{{"RBS", 4}, {"NRA", 3}}};
    require(schema.width() == 7 && schema.offset("NRA") == 4, "packed spectrum mapping");
    rejects([&] { schema.offset("unknown"); });

    ibeamcore::Counts x{2, 4}, edges{-.5, .5, 1.5}, wide{-.5, 1.5};
    auto y = ibeamcore::processing::rebin(x, edges, wide);
    near(y[0], 6);
    auto identity = ibeamcore::processing::rebin(x, edges, edges);
    require(identity == x, "identity rebin");
    ibeamcore::Counts partial{0, 1};
    auto split = ibeamcore::processing::rebin(x, edges, partial);
    near(split[0], 3);
    ibeamcore::Counts outside{-1, 2};
    rejects([&] { ibeamcore::processing::rebin(x, edges, outside, ibeamcore::processing::Coverage::RequireFull); });
    rejects([&] { ibeamcore::processing::rebin(x, edges, edges, x); });
    ibeamcore::Counts bad{0, 0, 2};
    rejects([&] { ibeamcore::processing::rebin(x, bad, edges); });
    auto d = experiment().setup.measurements[0].detector;
    ibeamcore::Counts calibrated(3);
    ibeamcore::channel_edges(d, calibrated);
    require(calibrated == edges, "edge convention");
    d.calibrationLinear = -1;
    rejects([&] { ibeamcore::channel_edges(d, calibrated); });
    ibeamcore::processing::PileupWorkspace workspace;
    ibeamcore::Counts input{2, 4, 1}, piled(5), recovered(3);
    double tau = .01, t = 10, l = 8;
    ibeamcore::processing::apply_pileup(input, piled, t, l, tau, workspace);
    double total = 7, a = tau / t * std::exp(-tau * total / t);
    for (std::size_t i = 0; i < piled.size(); ++i) {
        double convolution = 0;
        for (std::size_t j = 0; j < input.size(); ++j)
            if (i >= j && i - j < input.size())
                convolution += input[j] * input[i - j];
        near(piled[i],
             l / t * ((i < input.size() ? input[i] * (1 - 2 * a * total) : 0) + a * convolution));
    }
    ibeamcore::processing::remove_pileup(piled, recovered, t, l, tau);
    for (std::size_t i = 0; i < input.size(); ++i)
        near(recovered[i], input[i]);
    rejects([&] { ibeamcore::processing::apply_pileup(input, piled, t, 11, tau, workspace); });
    for (double occupancy : {.1, 1., 2., 7.}) {
        const double shaping = occupancy * t / total;
        ibeamcore::processing::apply_pileup(input, piled, t, l, shaping, workspace);
        const double factor = shaping / t * std::exp(-occupancy);
        for (std::size_t i = 0; i < piled.size(); ++i) {
            double convolution = 0;
            for (std::size_t j = 0; j < input.size(); ++j)
                if (i >= j && i - j < input.size()) convolution += input[j] * input[i - j];
            const double original = i < input.size() ? input[i] : 0;
            near(piled[i], l / t * (original - 2 * factor * total * original + factor * convolution));
        }
        ibeamcore::processing::remove_pileup(piled, recovered, t, l, shaping);
        for (std::size_t i = 0; i < input.size(); ++i) near(recovered[i], input[i]);
    }
    ibeamcore::Counts zero(3), zero_piled(5);
    ibeamcore::processing::apply_pileup(zero, zero_piled, t, l, 0, workspace);
    ibeamcore::processing::remove_pileup(zero_piled, recovered, t, l, 0);
    require(recovered == zero, "zero inverse");
}
void generation_tests(const std::filesystem::path &root) {
    ibeamai::generation::GenerationPlan plan{experiment(),
                                    {{"thickness", ibeamcore::LayerThickness{0}, "1e15 atoms/cm2"}}};
    ibeamcore::simulation::DummySimulator sim(32);
    ibeamcore::Counts rows{100, 200, 300};
    auto result = ibeamai::generation::generate(plan, rows, 3, sim, root / "dataset",
                                       ibeamai::generation::FailurePolicy::Stop, {}, "seed=42", 1);
    require(result.accepted == 3, "accepted records");
    ibeamai::datasets::Reader reader(root / "dataset");
    require(reader.metadata().provenance.find("seed=42") != std::string::npos,
            "provenance missing");
    ibeamai::datasets::Record record;
    std::size_t n = 0;
    while (reader.next(record)) {
        require(record.sample_index == n && record.parameters[0] == rows[n], "record order");
        ibeamcore::simulation::Result expected;
        auto x = plan.reference;
        x.sample.layers[0].thickness = rows[n];
        sim.simulate(x, expected);
        require(expected.spectra[0].counts == record.result.spectra[0].counts,
                "deterministic spectra");
        ++n;
    }
    require(n == 3, "record count");
    reader.rewind();
    require(reader.next(record) && record.sample_index == 0, "rewind");
    require(reader.maximum_spectrum_lengths().at("RBS") == 32, "maximum spectrum length");
    require(reader.next(record) && record.sample_index == 1, "length scan preserves cursor");
    {
        ibeamai::datasets::Metadata variable;
        variable.reference = experiment();
        auto second = variable.reference.setup.measurements.front();
        second.label = "second";
        variable.reference.setup.measurements.push_back(second);
        variable.requested = 4;
        ibeamai::datasets::Writer writer(root / "variable-lengths", variable, 1);
        ibeamai::datasets::Record row;
        for (std::size_t i = 0; i < 4; ++i) {
            row.sample_index = i;
            row.sample_id = std::to_string(i);
            row.result.failure.reset();
            if (i == 1) {
                row.result.spectra.clear();
                row.result.failure = ibeamcore::simulation::Failure{"RBS", "test failure"};
            } else {
                row.result.spectra = {{"RBS", ibeamcore::Counts(i == 2 ? 11 : 2, 1)},
                                      {"second", ibeamcore::Counts(i == 0 ? 9 : 3, 1)}};
            }
            writer.append(row);
        }
        writer.finish();
        const auto lengths = ibeamai::datasets::Reader(root / "variable-lengths").maximum_spectrum_lengths();
        require(lengths.at("RBS") == 11 && lengths.at("second") == 9,
                "independent detector maxima across shards and failures");
    }
    rejects([&] { ibeamai::generation::generate(plan, rows, 3, sim, root / "dataset"); });
    ibeamcore::Counts invalid{100, -1, 200};
    auto recorded = ibeamai::generation::generate(plan, invalid, 3, sim, root / "record",
                                         ibeamai::generation::FailurePolicy::Record);
    require(recorded.accepted == 2 && recorded.failed == 1, "record policy");
    ibeamai::datasets::Reader failures(root / "record");
    require(failures.next(record) && failures.next(record) && record.result.failure.has_value(),
            "stored failure");
    auto discarded = ibeamai::generation::generate(plan, invalid, 3, sim, root / "discard",
                                          ibeamai::generation::FailurePolicy::Discard);
    require(discarded.accepted == 2 && discarded.discarded == 1, "discard policy");
    rejects([&] { ibeamai::generation::generate(plan, invalid, 3, sim, root / "stop"); });
    rejects([&] { ibeamai::datasets::Reader incomplete(root / "stop"); });
    auto cancelled =
        ibeamai::generation::generate(plan, rows, 3, sim, root / "cancel", ibeamai::generation::FailurePolicy::Stop,
                             [&](std::size_t done, std::size_t) {
                                 if (done == 1)
                                     sim.request_stop();
                             });
    require(cancelled.cancelled, "cancel flag");
    rejects([&] { ibeamai::datasets::Reader incomplete(root / "cancel"); });
    sim.reset_stop();
    // The generator must submit bounded batches rather than serial simulate calls.
    struct BatchProbe final : ibeamcore::simulation::Simulator {
        std::vector<std::size_t> sizes;
        ibeamcore::simulation::DummySimulator backend{32};
        void simulate(const ibeamcore::Experiment &, ibeamcore::simulation::Result &) override {
            throw std::logic_error("generator used serial simulation");
        }
        std::string provenance() const override { return "batch-probe"; }
        std::vector<ibeamcore::simulation::Result> simulate_batch(std::span<const ibeamcore::Experiment> inputs,
                                                       ibeamcore::simulation::Progress progress) override {
            sizes.push_back(inputs.size());
            std::vector<ibeamcore::simulation::Result> results(inputs.size());
            for (std::size_t i = 0; i < inputs.size(); ++i) {
                backend.simulate(inputs[i], results[i]);
                if (progress)
                    progress(i + 1, inputs.size());
            }
            return results;
        }
    } batched;
    ibeamcore::Counts batch_rows{100, 200, 300, 400, 500};
    auto batched_summary = ibeamai::generation::generate(plan, batch_rows, 5, batched, root / "batched",
                                                ibeamai::generation::FailurePolicy::Stop, {}, "", 3, 2);
    require(batched_summary.accepted == 5 && batched.sizes == std::vector<std::size_t>{2, 2, 1},
            "bounded backend batches");
    ibeamai::datasets::Reader batch_reader(root / "batched");
    std::size_t batch_index = 0;
    while (batch_reader.next(record)) {
        require(record.sample_index == batch_index &&
                    record.parameters[0] == batch_rows[batch_index],
                "batch source row identity");
        ++batch_index;
    }
    require(batch_index == 5, "batch result count");
    rejects([&] {
        ibeamai::generation::generate(plan, batch_rows, 5, batched, root / "zero-batch",
                             ibeamai::generation::FailurePolicy::Stop, {}, "", 3, 0);
    });
    {
        std::fstream f(root / "dataset" / "shard-0.ibd",
                       std::ios::in | std::ios::out | std::ios::binary);
        f.seekg(25);
        char c = 0;
        f.read(&c, 1);
        c ^= 1;
        f.seekp(25);
        f.write(&c, 1);
    }
    rejects([&] {
        reader.rewind();
        reader.next(record);
    });
    ibeamcore::Counts a(10), b(10);
    ibeamai::generation::Uniform range[]{{{1, 2}}};
    ibeamai::generation::sample_uniform(range, 10, 123, a);
    ibeamai::generation::sample_uniform(range, 10, 123, b);
    require(a == b, "sampling seed");
    for (double v : a)
        require(v >= 1 && v <= 2, "sampling bounds");
}
ibeamai::model::ParameterInputSchema &parameter_input(ibeamai::model::ForwardModelMetadata &f) {
    return std::get<ibeamai::model::ParameterInputSchema>(f.input_preparation);
}
ibeamcore::Experiment reference(const ibeamai::model::ForwardModelMetadata &f) {
    return {std::get<ibeamai::model::ParameterInputSchema>(f.input_preparation).reference_sample, f.reference_setup};
}
ibeamai::model::ModelMetadata metadata(ibeamai::model::Direction direction) {
    if (direction == ibeamai::model::Direction::Forward) {
        ibeamai::model::ForwardModelMetadata forward;
        forward.reference_setup = experiment().setup;
        parameter_input(forward).reference_sample = experiment().sample;
        parameter_input(forward).parameters = {{"thickness", ibeamcore::LayerThickness{0}, "1e15 atoms/cm2"}};
        forward.output_spectra.spectra = {{"RBS", 4}};
        forward.output_preparation = {{"RBS", {ibeamai::model::Rebin{}}}};
        return ibeamai::model::ModelMetadata(std::move(forward));
    }
    ibeamai::model::InverseModelMetadata inverse;
    inverse.reference_setup = experiment().setup;
    inverse.input_spectra.spectra = {{"RBS", 4}};
    inverse.input_preparation = {{"RBS", {ibeamai::model::Rebin{}}}};
    inverse.output_preparation.elements = {"Si", "O"};
    inverse.output_preparation.layers = 1;
    inverse.output_preparation.uncertainty = true;
    return ibeamai::model::ModelMetadata(std::move(inverse));
}
#ifdef IBEAMLAB_TEST_ONNX
void forward_contract_tests() {
    auto m = metadata(ibeamai::model::Direction::Forward);
    auto &f = std::get<ibeamai::model::ForwardModelMetadata>(m.model);
    f.output_preparation.clear();
    parameter_input(f).reference_sample.layers[0].species[0].isotopes = {{28, 1}};
    auto package =
        ibeamai::model::Package::from_onnx(std::filesystem::path(IBEAMLAB_FIXTURES) / "forward.onnx", m);
    auto variants = package;
    variants.set_cpu_tiled_graph(std::filesystem::path(IBEAMLAB_FIXTURES) / "forward.onnx");
    ibeamai::inference::ForwardModel automatic(variants);
    require(automatic.options().graph_variant == ibeamai::inference::GraphVariant::CpuTiled,
            "single-thread CPU resolves optional graph");
    ibeamai::inference::InferenceOptions default_graph;
    default_graph.graph_variant = ibeamai::inference::GraphVariant::Default;
    ibeamai::inference::ForwardModel original_graph(variants, default_graph);
    require(original_graph.options().graph_variant == ibeamai::inference::GraphVariant::Default,
            "explicit default graph overrides auto");
    default_graph.graph_variant = ibeamai::inference::GraphVariant::CpuTiled;
    rejects([&] { ibeamai::inference::ForwardModel missing(package, default_graph); });
    default_graph.intra_op_threads = 2;
    rejects([&] { ibeamai::inference::ForwardModel incompatible(variants, default_graph); });
    variants.cpu_tiled_graph = {std::byte{1}};
    ibeamai::inference::InferenceOptions multi;
    multi.intra_op_threads = 2;
    ibeamai::inference::ForwardModel bypass_invalid_optional(variants, multi);
    require(bypass_invalid_optional.options().graph_variant == ibeamai::inference::GraphVariant::Default,
            "multithread CPU never initializes optional graph");
    rejects([&] { ibeamai::inference::ForwardModel selected_invalid(variants); });
    ibeamai::inference::ForwardModel forward(package);
    require(forward.options().graph_variant == ibeamai::inference::GraphVariant::Default,
            "legacy packages resolve default graph");
    ibeamai::inference::InferenceOptions cpu_options;
    cpu_options.intra_op_threads = 2;
    cpu_options.enable_graph_optimizations = false;
    ibeamai::inference::ForwardModel tuned(package, cpu_options);
    require(tuned.options().intra_op_threads == 2 && !tuned.options().enable_graph_optimizations,
            "C++ inference options snapshot");
    const auto available = ibeamai::inference::available_execution_providers();
    ibeamai::inference::InferenceOptions cuda_options;
    cuda_options.execution_provider = ibeamai::inference::ExecutionProvider::Cuda;
    if (std::getenv("IBEAMLAB_TEST_CUDA")) {
        require(std::find(available.begin(), available.end(), "cuda") != available.end(), "CUDA runtime required");
        ibeamai::inference::ForwardModel gpu(variants, cuda_options);
        require(gpu.options().graph_variant == ibeamai::inference::GraphVariant::Default,
                "CUDA never initializes optional CPU graph");
        near(gpu.predict(reference(f)).spectra[0].counts.back(), 400);
        ibeamai::inference::InverseModel inverse_gpu(ibeamai::model::Package::from_onnx(
            std::filesystem::path(IBEAMLAB_FIXTURES) / "inverse.onnx", metadata(ibeamai::model::Direction::Inverse)), cuda_options);
        ibeamai::inference::Prediction prediction;
        const std::vector<ibeamcore::Spectrum> spectra{{"RBS", {1, 2, 3, 4}}};
        inverse_gpu.predict_reference(spectra, prediction);
        near(prediction.values[0], 10);
    } else if (std::find(available.begin(), available.end(), "cuda") == available.end()) {
        rejects([&] { ibeamai::inference::ForwardModel unavailable(package, cuda_options); });
    }
    auto reference = ::reference(f);
    ibeamcore::simulation::Result output;
    forward.predict(reference, output);
    const auto *storage = output.spectra[0].counts.data();
    auto changed = reference;
    changed.sample.layers[0].thickness = 125;
    changed.setup.measurements[0].detector.info = "display-only information";
    forward.predict(changed, output);
    near(output.spectra[0].counts[3], 500);
    require(output.spectra[0].counts.data() == storage, "forward result buffer reuse");

    // Every immutable part of the experiment must still be checked without
    // serializing it. Each case starts from the same valid reference.
    auto invalid = [&](auto mutate) {
        auto x = reference;
        mutate(x);
        rejects([&] { forward.predict(x, output); });
        forward.predict(reference, output);
        near(output.spectra[0].counts[0], 100);
    };
    invalid([](auto &x) { x.sample.layers.clear(); });
    invalid([](auto &x) { x.sample.layers.push_back(x.sample.layers[0]); });
    invalid([](auto &x) { x.sample.layers[0].roughness = 1; });
    invalid([](auto &x) { x.sample.layers[0].porosityFraction = .1; });
    invalid([](auto &x) { x.sample.layers[0].poreDiameter = 1; });
    invalid([](auto &x) { x.sample.layers[0].species.pop_back(); });
    invalid([](auto &x) {
        std::reverse(x.sample.layers[0].species.begin(), x.sample.layers[0].species.end());
    });
    invalid([](auto &x) { x.sample.layers[0].species[0].element = "C"; });
    invalid([](auto &x) { x.sample.layers[0].species[0].concentration = .4; });
    invalid([](auto &x) {
        x.sample.layers[0].species[0].concentration = .4;
        x.sample.layers[0].species[1].concentration = .6;
    });
    invalid([](auto &x) { x.sample.layers[0].species[0].isotopes.clear(); });
    invalid([](auto &x) { x.sample.layers[0].species[0].isotopes[0].massNumber = 29; });
    invalid([](auto &x) { x.sample.layers[0].species[0].isotopes[0].fraction = .5; });
    invalid([](auto &x) { x.setup.measurements.clear(); });
    invalid([](auto &x) { x.setup.measurements[0].label = "unknown"; });
    invalid([](auto &x) { x.setup.measurements[0].beam.particle = "He"; });
    invalid([](auto &x) { x.setup.measurements[0].beam.energy = 3000; });
    invalid([](auto &x) { x.setup.measurements[0].beam.spread = 1; });
    invalid([](auto &x) { x.setup.measurements[0].detector.resolution = 1; });
    invalid([](auto &x) { x.setup.measurements[0].detector.calibrationLinear = 2; });
    invalid([](auto &x) { x.setup.measurements[0].detector.calibrationOffset = 1; });
    invalid([](auto &x) { x.setup.measurements[0].detector.calibrationQuadratic = .1; });
    invalid([](auto &x) { x.setup.measurements[0].acquisition.particlesSr = 2000; });
    invalid([](auto &x) { x.setup.measurements[0].acquisition.realTime = 11; });
    invalid([](auto &x) { x.setup.measurements[0].acquisition.liveTime = 9; });
    invalid([](auto &x) { x.sample.layers[0].thickness = -1; });
    invalid(
        [](auto &x) { x.sample.layers[0].thickness = std::numeric_limits<double>::quiet_NaN(); });

    // Resolve all supported target types, including coupled compositions and
    // deliberately non-structural input column order.
    parameter_input(f).parameters = {{"energy", ibeamcore::BeamEnergy{"RBS"}, "keV"},
                          {"oxygen", ibeamcore::SpeciesConcentration{0, "O"}, ""},
                          {"linear", ibeamcore::CalibrationLinear{"RBS"}, ""},
                          {"thickness", ibeamcore::LayerThickness{0}, ""},
                          {"resolution", ibeamcore::DetectorResolution{"RBS"}, ""},
                          {"offset", ibeamcore::CalibrationOffset{"RBS"}, ""},
                          {"silicon", ibeamcore::SpeciesConcentration{0, "Si"}, ""},
                          {"spread", ibeamcore::BeamSpread{"RBS"}, ""},
                          {"exposure", ibeamcore::ParticlesSr{"RBS"}, ""},
                          {"quadratic", ibeamcore::CalibrationQuadratic{"RBS"}, ""}};
    // Distinct coefficients expose incorrect column placement in the graph.
    f.input_transform.steps = {ibeamai::model::MultiplyScale{{1, 2, 3, 4, 5, 6, 7, 8, 9, 10}}};
    ibeamai::inference::ForwardModel varied(ibeamai::model::Package::from_onnx(
        std::filesystem::path(IBEAMLAB_FIXTURES) / "forward_parameters.onnx", m));
    auto x = reference;
    const ibeamcore::Counts values{2100, .25, 2, 123, 4, 5, .75, 6, 1200, .01};
    double expected = 0;
    for (std::size_t i = 0; i < values.size(); ++i) {
        ibeamcore::write_parameter(x, parameter_input(f).parameters[i].target, values[i]);
        expected += values[i] * (i + 1);
    }
    near(varied.predict(x).spectra[0].counts[0], expected);
    auto bad = x;
    bad.sample.layers[0].species[0].concentration = -.25;
    bad.sample.layers[0].species[1].concentration = 1.25;
    rejects([&] { varied.predict(bad); });
    bad = x;
    bad.setup.measurements[0].beam.energy = 0;
    rejects([&] { varied.predict(bad); });
    bad = x;
    bad.setup.measurements[0].detector.calibrationOffset = std::numeric_limits<double>::infinity();
    rejects([&] { varied.predict(bad); });
    auto negative = package;
    std::get<ibeamai::model::ForwardModelMetadata>(negative.metadata.model).input_transform.steps = {
        ibeamai::model::MultiplyScale{{-1}}};
    ibeamai::inference::ForwardModel negative_output(negative);
    rejects([&] { negative_output.predict(reference); });
}
#endif
void package_tests(const std::filesystem::path &root) {
    ibeamai::inference::InferenceOptions tuning;
    tuning.validate();
    tuning.device_id = -1;
    rejects([&] { tuning.validate(); });
    tuning = {};
    tuning.intra_op_threads = 0;
    rejects([&] { tuning.validate(); });
    tuning = {};
    tuning.inter_op_threads = 0;
    rejects([&] { tuning.validate(); });
    tuning = {};
    tuning.execution_provider = static_cast<ibeamai::inference::ExecutionProvider>(100);
    rejects([&] { tuning.validate(); });
    ibeamai::model::Package package;
    package.metadata = metadata(ibeamai::model::Direction::Forward);
    package.graph = {std::byte{1}, std::byte{2}};
    package.write(root / "model.ibm");
    auto opened = ibeamai::model::Package::open(root / "model.ibm");
    require(opened.metadata.direction() == ibeamai::model::Direction::Forward, "forward variant direction");
    require(parameter_input(std::get<ibeamai::model::ForwardModelMetadata>(opened.metadata.model)).parameters[0].name ==
                "thickness",
            "forward input schema round trip");
    {
        std::ifstream file(root / "model.ibm", std::ios::binary);
        char magic[8];
        file.read(magic, 8);
        require(std::string_view(magic, 8) == "IBMODEL1", "package must use format 1");
    }
    auto variant_storage = package;
    variant_storage.cpu_tiled_graph = {std::byte{3}, std::byte{4}};
    variant_storage.write(root / "variants.ibm");
    auto variant_loaded = ibeamai::model::Package::open(root / "variants.ibm");
    require(variant_loaded.graph == package.graph &&
            variant_loaded.cpu_tiled_graph == variant_storage.cpu_tiled_graph,
            "both graph payloads round trip");
    {
        std::ifstream file(root / "variants.ibm", std::ios::binary);
        char magic[8]; file.read(magic, 8);
        require(std::string_view(magic, 8) == "IBMODEL2", "variants require format 2");
    }
    {
        std::fstream file(root / "variants.ibm", std::ios::binary | std::ios::in | std::ios::out);
        file.seekp(-1, std::ios::end); char corrupt=99; file.write(&corrupt, 1);
    }
    rejects([&] { ibeamai::model::Package::open(root / "variants.ibm"); });
    tuning = {};
    tuning.graph_variant = static_cast<ibeamai::inference::GraphVariant>(99);
    rejects([&] { tuning.validate(); });
    tuning = {};
    tuning.graph_variant = ibeamai::inference::GraphVariant::CpuTiled;
    tuning.execution_provider = ibeamai::inference::ExecutionProvider::Cuda;
    rejects([&] { tuning.validate(); });
    auto inverse_storage = package;
    inverse_storage.metadata = metadata(ibeamai::model::Direction::Inverse);
    std::get<ibeamai::model::InverseModelMetadata>(inverse_storage.metadata.model).input_transform = {
        {"RBS", {{ibeamai::model::Log1p{}, ibeamai::model::StandardScale{{1, 2, 3, 4}, {2}}}}}};
    inverse_storage.write(root / "inverse-storage.ibm");
    auto loaded_inverse = ibeamai::model::Package::open(root / "inverse-storage.ibm");
    require(loaded_inverse.metadata.direction() == ibeamai::model::Direction::Inverse,
            "inverse variant direction");
    const auto &inverse_spec = std::get<ibeamai::model::InverseModelMetadata>(loaded_inverse.metadata.model);
    require(inverse_spec.output_preparation.elements == std::vector<std::string>{"Si", "O"} &&
                inverse_spec.output_preparation.layers == 1 && inverse_spec.output_preparation.uncertainty,
            "inverse EDP schema round trip");
    require(std::holds_alternative<ibeamai::model::Log1p>(inverse_spec.input_transform[0].transform.steps[0]) &&
                std::get<ibeamai::model::StandardScale>(inverse_spec.input_transform[0].transform.steps[1]).mean ==
                    ibeamcore::Counts{1, 2, 3, 4},
            "ordered preprocessing round trip");
    auto switching = metadata(ibeamai::model::Direction::Forward);
    switching.model = inverse_spec;
    require(switching.direction() == ibeamai::model::Direction::Inverse && switching.input_width() == 4 &&
                switching.output_width() == 6,
            "direction follows active variant");
    switching.validate();
    std::get<ibeamai::model::InverseModelMetadata>(switching.model).output_preparation.elements = {"Si", "Si"};
    rejects([&] { switching.validate(); });
    rejects([&] { ibeamai::inference::ForwardModel wrong_direction(inverse_storage); });

    require(opened.graph == package.graph && opened.metadata.input_width() == 1,
            "package round trip");
    auto layer_package = package;
    auto &layer_forward = std::get<ibeamai::model::ForwardModelMetadata>(layer_package.metadata.model);
    layer_forward.input_preparation = ibeamai::model::LayerInputSchema{{"Si", "O"}};
    layer_forward.input_transform.steps = {ibeamai::model::MultiplyScale{{.01, .02}}};
    layer_package.write(root / "layers-storage.ibm");
    auto layer_loaded = ibeamai::model::Package::open(root / "layers-storage.ibm");
    require(layer_loaded.metadata.layer_input() && layer_loaded.metadata.input_rank() == 3 &&
                layer_loaded.metadata.input_width() == 2, "layer input rank and width round trip");
    const auto &layer_schema = std::get<ibeamai::model::LayerInputSchema>(
        std::get<ibeamai::model::ForwardModelMetadata>(layer_loaded.metadata.model).input_preparation);
    require(layer_schema.elements == std::vector<std::string>{"Si", "O"} &&
                std::get<ibeamai::model::MultiplyScale>(std::get<ibeamai::model::ForwardModelMetadata>(layer_loaded.metadata.model).input_transform.steps[0]).factors == ibeamcore::Counts{.01, .02},
            "layer element order and per-element preprocessing round trip");
    require(layer_schema.isotope_compositions.size() == 2 &&
            !layer_schema.isotope_compositions[0].isotopes.empty(), "package stores explicit isotope assumptions");
    auto &invalid_layers = std::get<ibeamai::model::LayerInputSchema>(layer_forward.input_preparation);
    invalid_layers.elements = {"Si", "Si"};
    rejects([&] { layer_package.validate(); });
    invalid_layers.elements = {"Si", "O"};
    layer_forward.input_transform.steps = {ibeamai::model::MultiplyScale{{1, 2, 3}}};
    rejects([&] { layer_package.validate(); });
    rejects([&] { package.write(root / "model.ibm"); });
    std::get<ibeamai::model::ForwardModelMetadata>(opened.metadata.model).input_transform.steps = {
        ibeamai::model::StandardScale{{0}, {0}}};
    rejects([&] { opened.validate(); });
    {
        std::fstream f(root / "model.ibm", std::ios::in | std::ios::out | std::ios::binary);
        f.seekp(-1, std::ios::end);
        char c = 5;
        f.write(&c, 1);
    }
    rejects([&] { ibeamai::model::Package::open(root / "model.ibm"); });
#ifdef IBEAMLAB_TEST_ONNX
    forward_contract_tests();
    auto forward_package =
        ibeamai::model::Package::from_onnx(std::filesystem::path(IBEAMLAB_FIXTURES) / "forward.onnx",
                                  metadata(ibeamai::model::Direction::Forward));
    ibeamai::inference::ForwardModel forward(forward_package);
    auto x = experiment();
    auto out = forward.predict(x);
    require(out.spectra[0].counts.size() == 4, "forward width");
    for (int i = 0; i < 4; ++i)
        near(out.spectra[0].counts[i], 100 * (i + 1));
    std::vector<ibeamcore::Experiment> forward_batch{x, x};
    auto batch_results = forward.predict_batch(forward_batch);
    require(batch_results.size() == 2 &&
                batch_results[1].spectra[0].counts == out.spectra[0].counts,
            "forward batch parity");
    auto changed = x;
    changed.setup.measurements[0].beam.energy += 1;
    rejects([&] { forward.predict(changed); });
    std::get<ibeamai::model::ForwardModelMetadata>(forward_package.metadata.model)
        .output_preparation[0]
        .steps.insert(std::get<ibeamai::model::ForwardModelMetadata>(forward_package.metadata.model)
                          .output_preparation[0]
                          .steps.begin(),
                      ibeamai::model::ExposureScale{});
    ibeamai::inference::ForwardModel corrected(forward_package);
    changed = x;
    changed.setup.measurements[0].acquisition.particlesSr *= 2;
    near(corrected.predict(changed).spectra[0].counts[0], 200);
    auto inverse_package =
        ibeamai::model::Package::from_onnx(std::filesystem::path(IBEAMLAB_FIXTURES) / "inverse.onnx",
                                  metadata(ibeamai::model::Direction::Inverse));
    inverse_package.write(root / "inverse.ibm");
    ibeamai::inference::InverseModel inverse(ibeamai::model::Package::open(root / "inverse.ibm"));
    ibeamai::inference::InverseInput input{x.setup, {{"RBS", {1, 2, 3, 4}}}, false};
    auto prediction = inverse.predict(input);
    near(prediction.values[0], 10);
    near(prediction.values[1], 20);
    near(prediction.presence_probability[0], .8);
    near(prediction.posterior_std[1], .3);
    require(prediction.uncertainty_predicted, "uncertainty metadata");
    std::vector<ibeamai::inference::InverseInput> inverse_batch{input, input};
    auto batch_predictions = inverse.predict_batch(inverse_batch);
    require(batch_predictions.size() == 2 && batch_predictions[1].values == prediction.values,
            "inverse batch parity");
    ibeamai::inference::Prediction prepared;
    inverse.predict_reference(input.spectra, prepared);
    require(prediction.values == prepared.values, "prepared parity");
    auto exposure_input = input;
    exposure_input.setup.measurements[0].acquisition.particlesSr *= 2;
    for (auto &v : exposure_input.spectra[0].counts)
        v *= 2;
    std::get<ibeamai::model::InverseModelMetadata>(inverse_package.metadata.model)
        .input_preparation[0]
        .steps.push_back(ibeamai::model::ExposureScale{});
    ibeamai::inference::InverseModel exposure_inverse(inverse_package);
    near(exposure_inverse.predict(exposure_input).values[0], prediction.values[0]);
    auto calibrated_input = input;
    calibrated_input.setup.measurements[0].detector.calibrationLinear = .5;
    calibrated_input.setup.measurements[0].detector.calibrationOffset = -.25;
    calibrated_input.spectra[0].counts = {.5, .5, 1, 1, 1.5, 1.5, 2, 2};
    near(inverse.predict(calibrated_input).values[0], prediction.values[0]);
    std::get<ibeamai::model::InverseModelMetadata>(inverse_package.metadata.model)
        .input_preparation[0]
        .steps.insert(std::get<ibeamai::model::InverseModelMetadata>(inverse_package.metadata.model)
                          .input_preparation[0]
                          .steps.begin(),
                      ibeamai::model::RemovePileup{.01});
    inverse_package.write(root / "inverse-pileup.ibm");
    ibeamai::inference::InverseModel pileup_inverse(ibeamai::model::Package::open(root / "inverse-pileup.ibm"));
    auto piled_input = input;
    piled_input.spectra[0].counts.resize(7);
    ibeamcore::processing::PileupWorkspace workspace;
    ibeamcore::processing::apply_pileup(input.spectra[0].counts, piled_input.spectra[0].counts, 10, 8, .01,
                             workspace);
    near(pileup_inverse.predict(piled_input).values[0], prediction.values[0]);
    piled_input = input;
    piled_input.pileup_already_removed = true;
    near(pileup_inverse.predict(piled_input).values[0], prediction.values[0]);
    std::get<ibeamai::model::ForwardModelMetadata>(forward_package.metadata.model)
        .output_preparation[0]
        .steps.push_back(ibeamai::model::Pileup{.00001});
    forward_package.write(root / "forward-pileup.ibm");
    ibeamai::inference::ForwardModel pileup_forward(ibeamai::model::Package::open(root / "forward-pileup.ibm"));
    auto forward_piled = pileup_forward.predict(x);
    ibeamai::inference::InferenceOptions bare_options;
    bare_options.apply_pileup = false;
    ibeamai::inference::ForwardModel bare_forward(ibeamai::model::Package::open(root / "forward-pileup.ibm"), bare_options);
    require(bare_forward.predict(x).spectra[0].counts == out.spectra[0].counts,
            "disable declared pileup without changing count scaling");
    require(bare_forward.spectrum_channels()[0] == 4, "disabled pileup retains bare width");
    ibeamcore::Counts expected_piled(7);
    ibeamcore::processing::apply_pileup(out.spectra[0].counts, expected_piled, 10, 8, .00001, workspace);
    for (std::size_t i = 0; i < expected_piled.size(); ++i)
        near(forward_piled.spectra[0].counts[i], expected_piled[i]);
    input.setup.measurements[0].beam.energy += 1;
    rejects([&] { inverse.predict(input); });
    auto scaled_inverse_package = inverse_package;
    std::get<ibeamai::model::InverseModelMetadata>(scaled_inverse_package.metadata.model).output_transform.steps = {
        ibeamai::model::MultiplyScale{{1000}}};
    scaled_inverse_package.write(root / "edp-scale.ibm");
    ibeamai::inference::InverseModel scaled_inverse(ibeamai::model::Package::open(root / "edp-scale.ibm"));
    auto scaled_result = scaled_inverse.predict(piled_input);
    near(scaled_result.values[0], 10000);
    near(scaled_result.presence_probability[0], .8);
    near(scaled_result.posterior_std[0], 200);
    auto preprocessing_package =
        ibeamai::model::Package::from_onnx(std::filesystem::path(IBEAMLAB_FIXTURES) / "forward.onnx",
                                  metadata(ibeamai::model::Direction::Forward));
    auto &pre = std::get<ibeamai::model::ForwardModelMetadata>(preprocessing_package.metadata.model);
    pre.input_transform.steps = {ibeamai::model::MinMaxScale{{0}, {200}}};
    pre.output_transform = {{"RBS", {{ibeamai::model::MultiplyScale{{1000}}}}}};
    preprocessing_package.write(root / "preprocessing.ibm");
    ibeamai::inference::ForwardModel scaled_forward(ibeamai::model::Package::open(root / "preprocessing.ibm"));
    near(scaled_forward.predict(x).spectra[0].counts[0], 500);
    pre.input_transform.steps = {ibeamai::model::CustomTransform{"missing.forward", 1, {}}};
    rejects([&] { ibeamai::inference::ForwardModel unavailable_custom(preprocessing_package); });
    ibeamai::processing::register_custom_transform(
        "test.forward", 1, [](std::span<float> values, const ibeamai::model::CustomParameters &parameters) {
            for (auto &v : values)
                v *= static_cast<float>(parameters.at("factor")[0]);
        });
    pre.input_transform.steps = {ibeamai::model::CustomTransform{"test.forward", 1, {{"factor", {.5}}}}};
    pre.output_preparation.clear();
    pre.output_transform.clear();
    preprocessing_package.write(root / "custom.ibm");
    ibeamai::inference::ForwardModel custom_forward(ibeamai::model::Package::open(root / "custom.ibm"));
    near(custom_forward.predict(x).spectra[0].counts[0], 50);
    auto multi = metadata(ibeamai::model::Direction::Forward);
    auto &mf = std::get<ibeamai::model::ForwardModelMetadata>(multi.model);
    auto nra = mf.reference_setup.measurements[0];
    nra.label = "NRA";
    nra.beam.energy = 3000;
    nra.acquisition.particlesSr = 2000;
    mf.reference_setup.measurements.push_back(nra);
    mf.output_spectra.spectra.push_back({"NRA", 3});
    mf.output_preparation = {
        {"RBS", {ibeamai::model::ExposureScale{}, ibeamai::model::Rebin{}}},
        {"NRA", {ibeamai::model::ExposureScale{}, ibeamai::model::Rebin{}}}};
    mf.output_transform = {{"NRA", {{ibeamai::model::MultiplyScale{{.5}}}}}};
    require(mf.output_spectra.width() == 7 && mf.output_spectra.offset("NRA") == 4,
            "multi-spectrum graph mapping");
    auto multi_package = ibeamai::model::Package::from_onnx(
        std::filesystem::path(IBEAMLAB_FIXTURES) / "forward_multi.onnx", multi);
    multi_package.write(root / "multi-forward.ibm");
    ibeamai::inference::ForwardModel multi_forward(ibeamai::model::Package::open(root / "multi-forward.ibm"));
    auto requested = reference(mf);
    requested.setup.measurements[0].acquisition.particlesSr = 2000;
    requested.setup.measurements[1].acquisition.particlesSr = 1000;
    std::reverse(requested.setup.measurements.begin(), requested.setup.measurements.end());
    auto multi_output = multi_forward.predict(requested);
    require(multi_output.spectra[0].measurement == "RBS" &&
                multi_output.spectra[1].measurement == "NRA",
            "output measurement ordering");
    require(multi_output.spectra[0].counts.size() == 4 &&
                multi_output.spectra[1].counts.size() == 3,
            "different detector channel counts");
    near(multi_output.spectra[0].counts[0], 200);
    near(multi_output.spectra[1].counts[0], 125);
    std::reverse(requested.setup.measurements.begin(), requested.setup.measurements.end());
    auto reordered_output = multi_forward.predict(requested);
    require(reordered_output.spectra[0].counts == multi_output.spectra[0].counts &&
                reordered_output.spectra[1].counts == multi_output.spectra[1].counts,
            "measurement mapping refreshed between calls");
    auto duplicate = requested;
    duplicate.setup.measurements[1] = duplicate.setup.measurements[0];
    rejects([&] { multi_forward.predict(duplicate); });
    auto multi_inverse_metadata = metadata(ibeamai::model::Direction::Inverse);
    auto &mi = std::get<ibeamai::model::InverseModelMetadata>(multi_inverse_metadata.model);
    mi.reference_setup = mf.reference_setup;
    mi.input_spectra = mf.output_spectra;
    mi.input_preparation = {{"RBS", {ibeamai::model::ExposureScale{}, ibeamai::model::Rebin{}}},
                            {"NRA", {ibeamai::model::ExposureScale{}, ibeamai::model::Rebin{}}}};
    auto multi_inverse_package = ibeamai::model::Package::from_onnx(
        std::filesystem::path(IBEAMLAB_FIXTURES) / "inverse_multi.onnx", multi_inverse_metadata);
    multi_inverse_package.write(root / "multi-inverse.ibm");
    ibeamai::inference::InverseModel multi_inverse(ibeamai::model::Package::open(root / "multi-inverse.ibm"));
    ibeamai::inference::InverseInput multi_input{
        requested.setup, {{"NRA", {.5, 1, 1.5}}, {"RBS", {2, 4, 6, 8}}}, false};
    auto multi_prediction = multi_inverse.predict(multi_input);
    near(multi_prediction.values[0], 70);
    near(multi_prediction.values[1], 140);
    ibeamai::inference::Prediction multi_prepared;
    std::vector<ibeamcore::Spectrum> reference_spectra{{"NRA", {1, 2, 3}}, {"RBS", {1, 2, 3, 4}}};
    multi_inverse.predict_reference(reference_spectra, multi_prepared);
    near(multi_prepared.values[0], 70);
    multi_input.spectra.pop_back();
    rejects([&] { multi_inverse.predict(multi_input); });
    auto bad_multi = multi;
    std::get<ibeamai::model::ForwardModelMetadata>(bad_multi.model).output_spectra.spectra[1].measurement =
        "RBS";
    rejects([&] { bad_multi.validate(); });
    auto malformed = inverse_package;
    std::get<ibeamai::model::InverseModelMetadata>(malformed.metadata.model)
        .input_spectra.spectra[0]
        .channels = 5;
    rejects([&] { ibeamai::inference::InverseModel bad(malformed); });
#else
    rejects([&] { ibeamai::inference::ForwardModel unavailable(package); });
#endif
}
int main(int argc, char **argv) {
    try {
        const std::string suite = argc == 1 ? "all" : argv[1];
        if (argc > 2 || (suite != "all" && suite != "processing" && suite != "generation" &&
                         suite != "packages"))
            throw std::invalid_argument(
                "usage: ibeamlab_workflow_tests [processing|generation|packages]");
        if (suite == "all" || suite == "processing")
            processing_tests();
        if (suite == "all" || suite == "generation") {
            Temporary root;
            generation_tests(root.path);
        }
        if (suite == "all" || suite == "packages") {
            Temporary root;
            package_tests(root.path);
        }
        std::cout << suite << " tests passed\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
