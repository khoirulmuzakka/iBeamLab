#include <ibeamcore/isotopes.h>
#include "io.h"
#include <ibeamai/model/package.h>
namespace ibeamai::model {
namespace {
void encode_parameters(ibeamcore::detail::Encoder &e, std::span<const ibeamcore::ParameterSpec> parameters) {
    e.integer(parameters.size());
    for (const auto &p : parameters) {
        e.text(p.name);
        ibeamcore::detail::encode(e, p.target);
        e.text(p.unit);
    }
}
std::vector<ibeamcore::ParameterSpec> decode_parameters(ibeamcore::detail::Decoder &d) {
    std::vector<ibeamcore::ParameterSpec> parameters(d.count(100000));
    for (auto &p : parameters) {
        p.name = d.text();
        p.target = ibeamcore::detail::target(d);
        p.unit = d.text();
    }
    return parameters;
}
void encode_spectra(ibeamcore::detail::Encoder &e, const SpectraSchema &schema) {
    e.integer(schema.spectra.size());
    for (const auto &s : schema.spectra) {
        e.text(s.measurement);
        e.integer(s.channels);
        e.integer(static_cast<std::uint64_t>(s.state));
        e.text(s.unit);
    }
}
SpectraSchema decode_spectra(ibeamcore::detail::Decoder &d) {
    std::vector<SpectrumSpec> spectra(d.count(1024));
    for (auto &s : spectra) {
        s.measurement = d.text();
        s.channels = d.count(1000000);
        s.state = static_cast<SpectrumState>(d.count(1));
        s.unit = d.text();
    }
    return SpectraSchema{std::move(spectra)};
}
bool boolean(ibeamcore::detail::Decoder &d) {
    auto value = d.integer();
    if (value > 1)
        throw std::runtime_error("invalid boolean");
    return value != 0;
}
void encode_edp(ibeamcore::detail::Encoder &e, const EdpSchema &m) {
    e.integer(m.elements.size());
    for (const auto &element : m.elements)
        e.text(element);
    e.integer(m.layers);
    e.integer(m.uncertainty);
    e.text(m.unit);
}
void decode_edp(ibeamcore::detail::Decoder &d, EdpSchema &m) {
    m.elements.resize(d.count(256));
    for (auto &element : m.elements)
        element = d.text();
    m.layers = d.count(10000);
    m.uncertainty = boolean(d);
    m.unit = d.text();
}

void encode_tensor(ibeamcore::detail::Encoder &e, const TensorPipeline &pipeline) {
    e.integer(pipeline.size());
    for (const auto &step : pipeline) {
        e.integer(step.index());
        std::visit(
            [&](const auto &op) {
                using T = std::decay_t<decltype(op)>;
                if constexpr (std::is_same_v<T, MinMaxScale>) {
                    e.reals(op.minimum);
                    e.reals(op.maximum);
                    e.real(op.low);
                    e.real(op.high);
                    e.integer(op.clip);
                } else if constexpr (std::is_same_v<T, StandardScale>) {
                    e.reals(op.mean);
                    e.reals(op.deviation);
                } else if constexpr (std::is_same_v<T, MultiplyScale>)
                    e.reals(op.factors);
                else if constexpr (std::is_same_v<T, CustomTransform>) {
                    e.text(op.identifier);
                    e.integer(op.version);
                    e.integer(op.parameters.size());
                    for (const auto &[key, values] : op.parameters) {
                        e.text(key);
                        e.reals(values);
                    }
                }
            },
            step);
    }
}
TensorPipeline decode_tensor(ibeamcore::detail::Decoder &d) {
    TensorPipeline pipeline;
    auto count = d.count(1024);
    pipeline.reserve(count);
    for (std::size_t j = 0; j < count; ++j)
        switch (d.integer()) {
        case 0:
            pipeline.emplace_back(Log1p{});
            break;
        case 1: {
            MinMaxScale op;
            op.minimum = d.reals();
            op.maximum = d.reals();
            op.low = d.real();
            op.high = d.real();
            op.clip = boolean(d);
            pipeline.emplace_back(std::move(op));
            break;
        }
        case 2: {
            StandardScale op;
            op.mean = d.reals();
            op.deviation = d.reals();
            pipeline.emplace_back(std::move(op));
            break;
        }
        case 3:
            pipeline.emplace_back(MultiplyScale{d.reals()});
            break;
        case 4: {
            CustomTransform op;
            op.identifier = d.text();
            op.version = static_cast<std::uint32_t>(d.count(0xffffffffULL));
            auto n = d.count(1024);
            for (std::size_t k = 0; k < n; ++k) {
                auto name = d.text();
                auto values = d.reals();
                if (!op.parameters.emplace(name, std::move(values)).second)
                    throw std::runtime_error("duplicate custom parameter");
            }
            pipeline.emplace_back(std::move(op));
            break;
        }
        default:
            throw std::runtime_error("unknown preprocessing operation");
        }
    return pipeline;
}
void encode_spectrum_pipeline(ibeamcore::detail::Encoder &e, const SpectrumPipeline &pipeline) {
    e.integer(pipeline.size());
    for (const auto &entry : pipeline) {
        e.text(entry.measurement);
        e.integer(entry.steps.size());
        for (const auto &step : entry.steps) {
            e.integer(step.index());
            std::visit(
                [&](const auto &op) {
                    using T = std::decay_t<decltype(op)>;
                    if constexpr (std::is_same_v<T, Rebin>) {
                        e.integer(op.channels);
                        e.integer(op.require_full_coverage);
                    } else if constexpr (std::is_same_v<T, Pileup>) {
                        e.real(op.tau_seconds);
                        e.integer(static_cast<std::uint64_t>(op.acquisition));
                    } else if constexpr (std::is_same_v<T, RemovePileup>) {
                        e.real(op.tau_seconds);
                        e.real(op.relative_tolerance);
                        e.integer(static_cast<std::uint64_t>(op.acquisition));
                    }
                },
                step);
        }
    }
}
AcquisitionSource acquisition(ibeamcore::detail::Decoder &d) {
    auto value = d.integer();
    if (value > 1)
        throw std::runtime_error("unknown acquisition source");
    return static_cast<AcquisitionSource>(value);
}
SpectrumPipeline decode_spectrum_pipeline(ibeamcore::detail::Decoder &d) {
    SpectrumPipeline result(d.count(1024));
    for (auto &entry : result) {
        entry.measurement = d.text();
        auto n = d.count(1024);
        entry.steps.reserve(n);
        for (std::size_t j = 0; j < n; ++j)
            switch (d.integer()) {
            case 0:
                entry.steps.emplace_back(ExposureScale{});
                break;
            case 1: {
                Rebin op;
                op.channels = d.count(1000000);
                op.require_full_coverage = boolean(d);
                entry.steps.emplace_back(op);
                break;
            }
            case 2: {
                Pileup op;
                op.tau_seconds = d.real();
                op.acquisition = acquisition(d);
                entry.steps.emplace_back(op);
                break;
            }
            case 3: {
                RemovePileup op;
                op.tau_seconds = d.real();
                op.relative_tolerance = d.real();
                op.acquisition = acquisition(d);
                entry.steps.emplace_back(op);
                break;
            }
            default:
                throw std::runtime_error("unknown spectrum operation");
            }
    }
    return result;
}
void encode_stage(ibeamcore::detail::Encoder &e, const TransformPipeline &pipeline) {
    e.integer(static_cast<std::uint64_t>(pipeline.direction));
    e.integer(static_cast<std::uint64_t>(pipeline.location));
    encode_tensor(e, pipeline.steps);
}
TransformPipeline decode_stage(ibeamcore::detail::Decoder &d) {
    TransformPipeline pipeline;
    pipeline.direction = static_cast<TransformDirection>(d.count(1));
    pipeline.location = static_cast<TransformLocation>(d.count(1));
    pipeline.steps = decode_tensor(d);
    return pipeline;
}
void encode_transforms(ibeamcore::detail::Encoder &e, const SpectrumTransforms &pipelines) {
    e.integer(pipelines.size());
    for (const auto &entry : pipelines) {
        e.text(entry.measurement);
        encode_stage(e, entry.transform);
    }
}
SpectrumTransforms decode_transforms(ibeamcore::detail::Decoder &d) {
    SpectrumTransforms pipelines(d.count(1024));
    for (auto &entry : pipelines) {
        entry.measurement = d.text();
        entry.transform = decode_stage(d);
    }
    return pipelines;
}
void encode(ibeamcore::detail::Encoder &e, const ModelMetadata &m) {
    e.text("ibeamlab.model");
    e.integer(1);
    e.integer(m.direction() == Direction::Forward ? 0 : 1);
    if (const auto *f = std::get_if<ForwardModelMetadata>(&m.model)) {
        ibeamcore::detail::encode(e, f->reference_setup);
        e.integer(f->input_preparation.index());
        if (const auto *p = std::get_if<ParameterInputSchema>(&f->input_preparation)) {
            ibeamcore::detail::encode(e, p->reference_sample);
            encode_parameters(e, p->parameters);
        } else {
            const auto &layers = std::get<LayerInputSchema>(f->input_preparation);
            e.integer(layers.elements.size());
            for (const auto &element : layers.elements) {
                e.text(element);
                auto composition = layers.composition(element);
                e.integer(composition.size());
                for (const auto &isotope : composition) {
                    e.integer(isotope.massNumber); e.real(isotope.fraction);
                }
            }
        }
        encode_spectra(e, f->output_spectra);
        encode_stage(e, f->input_transform);
        encode_transforms(e, f->output_transform);
        encode_spectrum_pipeline(e, f->output_preparation);
    } else {
        const auto &i = std::get<InverseModelMetadata>(m.model);
        ibeamcore::detail::encode(e, i.reference_setup);
        encode_spectra(e, i.input_spectra);
        encode_edp(e, i.output_preparation);
        encode_spectrum_pipeline(e, i.input_preparation);
        encode_transforms(e, i.input_transform);
        encode_stage(e, i.output_transform);
    }
    e.text(m.input_name);
    e.text(m.output_name);
    e.text(m.provenance);
}
ModelMetadata decode(ibeamcore::detail::Decoder &d) {
    ModelMetadata m;
    if (d.text() != "ibeamlab.model" || d.integer() != 1)
        throw std::runtime_error("unsupported model contract; export a format-1 package with isotope assumptions");
    auto direction = d.integer();
    if (direction == 0) {
        ForwardModelMetadata f;
        f.reference_setup = ibeamcore::detail::setup(d);
        auto kind = d.integer();
        if (kind == 0) {
            ParameterInputSchema p;
            p.reference_sample = ibeamcore::detail::sample(d);
            p.parameters = decode_parameters(d);
            f.input_preparation = std::move(p);
        } else if (kind == 1) {
            LayerInputSchema layers;
            layers.elements.resize(d.count(256));
            for (auto &element : layers.elements) {
                element = d.text();
                ElementComposition composition;
                composition.element = element;
                composition.isotopes.resize(d.count(512));
                if (composition.isotopes.empty()) throw std::runtime_error("package isotope assumption must be explicit");
                for (auto &isotope : composition.isotopes) {
                    const auto mass = d.integer();
                    if (mass > 10000) throw std::runtime_error("invalid isotope mass number");
                    isotope.massNumber = static_cast<std::int32_t>(mass);
                    isotope.fraction = d.real();
                }
                layers.isotope_compositions.push_back(std::move(composition));
            }
            f.input_preparation = std::move(layers);
        } else throw std::runtime_error("unknown forward input schema");
        f.output_spectra = decode_spectra(d);
        f.input_transform = decode_stage(d);
        f.output_transform = decode_transforms(d);
        f.output_preparation = decode_spectrum_pipeline(d);
        m.model = std::move(f);
    } else if (direction == 1) {
        InverseModelMetadata i;
        i.reference_setup = ibeamcore::detail::setup(d);
        i.input_spectra = decode_spectra(d);
        decode_edp(d, i.output_preparation);
        i.input_preparation = decode_spectrum_pipeline(d);
        i.input_transform = decode_transforms(d);
        i.output_transform = decode_stage(d);
        m.model = std::move(i);
    } else
        throw std::runtime_error("unknown model direction");
    m.input_name = d.text();
    m.output_name = d.text();
    m.provenance = d.text();
    m.validate();
    return m;
}
} // namespace
void Package::validate() const {
    metadata.validate();
    if (graph.empty() || graph.size() > ibeamcore::detail::max_payload - 1024 ||
        cpu_tiled_graph.size() > ibeamcore::detail::max_payload - 1024 - graph.size())
        throw std::invalid_argument("invalid graph size");
}
Package Package::from_onnx(const std::filesystem::path &path, ModelMetadata metadata) {
    metadata.validate();
    auto size = std::filesystem::file_size(path);
    if (size == 0 || size > ibeamcore::detail::max_payload - 1024)
        throw std::invalid_argument("invalid ONNX file size");
    Package p;
    p.metadata = std::move(metadata);
    if (auto *forward = std::get_if<ForwardModelMetadata>(&p.metadata.model)) {
        if (auto *schema = std::get_if<LayerInputSchema>(&forward->input_preparation)) {
            std::vector<ElementComposition> resolved;
            resolved.reserve(schema->elements.size());
            for (const auto &element : schema->elements) {
                auto values = schema->composition(element);
                resolved.push_back({element, {values.begin(), values.end()}});
            }
            schema->isotope_compositions = std::move(resolved);
        } else {
            auto &sample = std::get<ParameterInputSchema>(forward->input_preparation).reference_sample;
            for (auto &layer : sample.layers)
                for (auto &species : layer.species)
                    if (species.isotopes.empty()) {
                        auto values = ibeamcore::resolved_isotopes(species);
                        species.isotopes.assign(values.begin(), values.end());
                    }
        }
    }
    p.graph.resize(static_cast<std::size_t>(size));
    std::ifstream f(path, std::ios::binary);
    f.read(reinterpret_cast<char *>(p.graph.data()), static_cast<std::streamsize>(size));
    if (!f)
        throw std::runtime_error("cannot read ONNX graph");
    p.validate();
    return p;
}
void Package::set_cpu_tiled_graph(const std::filesystem::path &path) {
    validate();
    auto candidate = from_onnx(path, metadata);
    if (candidate.graph.size() > ibeamcore::detail::max_payload - 1024 - graph.size())
        throw std::invalid_argument("combined graph size exceeds package limit");
    cpu_tiled_graph = std::move(candidate.graph);
}
void Package::write(const std::filesystem::path &path) const {
    validate();
    if (std::filesystem::exists(path))
        throw std::runtime_error("package already exists");
    ibeamcore::detail::Encoder e;
    encode(e, metadata);
    e.integer(graph.size());
    e.bytes.insert(e.bytes.end(), graph.begin(), graph.end());
    if (!cpu_tiled_graph.empty()) {
        e.integer(cpu_tiled_graph.size());
        e.bytes.insert(e.bytes.end(), cpu_tiled_graph.begin(), cpu_tiled_graph.end());
    }
    auto temp = path;
    temp += ".tmp";
    ibeamcore::detail::write_envelope(temp, cpu_tiled_graph.empty() ? "IBMODEL1" : "IBMODEL2", e);
    try {
        std::filesystem::rename(temp, path);
    } catch (...) {
        std::error_code ec;
        std::filesystem::remove(temp, ec);
        throw;
    }
}
Package Package::open(const std::filesystem::path &path) {
    std::ifstream file(path, std::ios::binary);
    std::array<char, 8> tag{};
    if (!file.read(tag.data(), tag.size())) throw std::runtime_error("invalid package header");
    const std::string_view magic(tag.data(), tag.size());
    if (magic != "IBMODEL1" && magic != "IBMODEL2")
        throw std::runtime_error("unsupported model package format or version");
    auto bytes = ibeamcore::detail::read_envelope(path, magic);
    ibeamcore::detail::Decoder d{bytes};
    Package p;
    p.metadata = decode(d);
    auto read_graph = [&](std::vector<std::byte> &destination) {
        const auto size = d.count(ibeamcore::detail::max_payload);
        if (!size || size > bytes.size() - d.offset)
            throw std::runtime_error("graph payload size mismatch");
        destination.assign(bytes.begin() + static_cast<std::ptrdiff_t>(d.offset),
                           bytes.begin() + static_cast<std::ptrdiff_t>(d.offset + size));
        d.offset += size;
    };
    read_graph(p.graph);
    if (magic == "IBMODEL2") read_graph(p.cpu_tiled_graph);
    d.finish();
    p.validate();
    return p;
}
} // namespace ibeamai::model
