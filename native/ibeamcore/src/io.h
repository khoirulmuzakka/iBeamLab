#pragma once
#include <ibeamcore/isotopes.h>
#include <array>
#include <bit>
#include <filesystem>
#include <fstream>
#include <ibeamcore/parameter.h>
#include <ibeamcore/spectrum.h>
#include <limits>
namespace ibeamcore::detail {
inline constexpr std::uint64_t max_payload = 512ULL * 1024 * 1024;
inline std::uint64_t checksum(std::span<const std::byte> bytes) {
    std::uint64_t hash = 14695981039346656037ULL;
    for (auto b : bytes) {
        hash ^= std::to_integer<unsigned char>(b);
        hash *= 1099511628211ULL;
    }
    return hash;
}
struct Encoder {
    std::vector<std::byte> bytes;
    void integer(std::uint64_t value) {
        for (int i = 0; i < 8; ++i)
            bytes.push_back(std::byte((value >> (8 * i)) & 255));
    }
    void real(double value) { integer(std::bit_cast<std::uint64_t>(value)); }
    void text(std::string_view value) {
        integer(value.size());
        for (unsigned char c : value)
            bytes.push_back(std::byte(c));
    }
    void reals(std::span<const double> values) {
        integer(values.size());
        for (double v : values)
            real(v);
    }
};
struct Decoder {
    std::span<const std::byte> bytes;
    std::size_t offset = 0;
    std::uint64_t integer() {
        if (bytes.size() - offset < 8)
            throw std::runtime_error("truncated binary data");
        std::uint64_t value = 0;
        for (int i = 0; i < 8; ++i)
            value |= std::uint64_t(std::to_integer<unsigned char>(bytes[offset++])) << (8 * i);
        return value;
    }
    std::size_t count(std::size_t limit = 1000000) {
        auto value = integer();
        if (value > limit)
            throw std::runtime_error("binary count exceeds limit");
        return static_cast<std::size_t>(value);
    }
    double real() { return std::bit_cast<double>(integer()); }
    std::string text() {
        auto n = count(1024 * 1024);
        if (n > bytes.size() - offset)
            throw std::runtime_error("truncated text");
        std::string s(reinterpret_cast<const char *>(bytes.data() + offset), n);
        offset += n;
        return s;
    }
    void reals_into(ibeamcore::Counts &values) {
        auto n = count(max_payload / 8);
        if (n > (bytes.size() - offset) / 8)
            throw std::runtime_error("truncated array");
        values.resize(n);
        for (auto &v : values)
            v = real();
    }
    ibeamcore::Counts reals() {
        ibeamcore::Counts values;
        reals_into(values);
        return values;
    }
    void finish() {
        if (offset != bytes.size())
            throw std::runtime_error("unexpected trailing data");
    }
};
inline void write_envelope(const std::filesystem::path &path, std::string_view magic,
                           const Encoder &encoder) {
    if (magic.size() != 8 || encoder.bytes.size() > max_payload)
        throw std::runtime_error("invalid envelope size");
    if (std::filesystem::exists(path))
        throw std::runtime_error("refusing to overwrite: " + path.string());
    Encoder header;
    header.integer(encoder.bytes.size());
    header.integer(checksum(encoder.bytes));
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    f.write(magic.data(), 8);
    f.write(reinterpret_cast<const char *>(header.bytes.data()), 16);
    f.write(reinterpret_cast<const char *>(encoder.bytes.data()),
            static_cast<std::streamsize>(encoder.bytes.size()));
    f.close();
    if (!f)
        throw std::runtime_error("cannot write envelope");
}
inline std::vector<std::byte> read_envelope(const std::filesystem::path &path,
                                            std::string_view magic) {
    auto size = std::filesystem::file_size(path);
    if (size < 24 || size > max_payload + 24)
        throw std::runtime_error("invalid envelope length");
    std::ifstream f(path, std::ios::binary);
    std::array<char, 8> tag{};
    f.read(tag.data(), 8);
    if (std::string_view(tag.data(), 8) != magic)
        throw std::runtime_error("unsupported format or version");
    std::array<std::byte, 16> h{};
    f.read(reinterpret_cast<char *>(h.data()), 16);
    Decoder header{h};
    auto n = header.integer(), hash = header.integer();
    if (n != size - 24)
        throw std::runtime_error("envelope length mismatch");
    std::vector<std::byte> bytes(static_cast<std::size_t>(n));
    f.read(reinterpret_cast<char *>(bytes.data()), static_cast<std::streamsize>(n));
    if (!f || checksum(bytes) != hash)
        throw std::runtime_error("envelope checksum mismatch");
    return bytes;
}
inline void encode(Encoder &e, const ibeamcore::ExperimentalSetup &setup) {
    e.text("ibeamlab.setup.geometry");
    e.integer(1);
    e.integer(setup.measurements.size());
    for (const auto &m : setup.measurements) {
        e.text(m.label);
        e.text(m.beam.particle);
        e.real(m.beam.energy);
        e.real(m.beam.spread);
        e.real(m.detector.calibrationLinear);
        e.real(m.detector.calibrationOffset);
        e.real(m.detector.calibrationQuadratic);
        e.real(m.detector.resolution);
        e.text(m.detector.info);
        e.real(m.detector.geometry.incidenceAngle);
        e.real(m.detector.geometry.exitAngle);
        e.real(m.detector.geometry.scatteringAngle);
        e.real(m.acquisition.effective_particles_sr());
        e.real(m.acquisition.realTime);
        e.real(m.acquisition.liveTime);
    }
}
inline void encode_layers(Encoder &e, const std::vector<ibeamcore::Layer> &layers) {
    e.integer(layers.size());
    for (const auto &l : layers) {
        e.real(l.thickness);
        e.real(l.roughness);
        e.real(l.porosityFraction);
        e.real(l.poreDiameter);
        e.integer(l.species.size());
        for (const auto &s : l.species) {
            e.text(s.element);
            e.real(s.concentration);
            const auto composition = ibeamcore::resolved_isotopes(s);
            e.integer(composition.size());
            for (const auto &i : composition) {
                e.integer(i.massNumber);
                e.real(0.0); // Reserved mass slot; identity is element plus mass number.
                e.real(i.fraction);
            }
        }
    }
}
inline void encode(Encoder &e, const ibeamcore::Sample &x) {
    // The marker is outside the supported legacy layer-count range.
    constexpr std::uint64_t foils_marker = 10001;
    if (!x.foils.empty())
        e.integer(foils_marker);
    encode_layers(e, x.layers);
    if (!x.foils.empty()) {
        e.integer(x.foils.size());
        for (const auto &foil : x.foils) {
            e.text(foil.measurement);
            e.real(foil.incidenceAngle);
            encode_layers(e, foil.layers);
        }
    }
}
inline void encode(Encoder &e, const ibeamcore::Experiment &x) {
    encode(e, x.sample);
    encode(e, x.setup);
}
inline ibeamcore::ExperimentalSetup setup(Decoder &d) {
    ibeamcore::ExperimentalSetup result;
    if (d.text() != "ibeamlab.setup.geometry" || d.integer() != 1)
        throw std::runtime_error("unsupported setup contract: explicit detector geometry is required");
    result.measurements.resize(d.count(1024));
    for (auto &m : result.measurements) {
        m.label = d.text();
        m.beam.particle = d.text();
        m.beam.energy = d.real();
        m.beam.spread = d.real();
        m.detector.calibrationLinear = d.real();
        m.detector.calibrationOffset = d.real();
        m.detector.calibrationQuadratic = d.real();
        m.detector.resolution = d.real();
        m.detector.info = d.text();
        m.detector.geometry.incidenceAngle = d.real();
        m.detector.geometry.exitAngle = d.real();
        m.detector.geometry.scatteringAngle = d.real();
        m.acquisition.particlesSr = d.real();
        m.acquisition.realTime = d.real();
        m.acquisition.liveTime = d.real();
    }
    result.validate();
    return result;
}
inline std::vector<ibeamcore::Layer> decode_layers(Decoder &d, std::size_t count) {
    std::vector<ibeamcore::Layer> layers(count);
    for (auto &l : layers) {
        l.thickness = d.real();
        l.roughness = d.real();
        l.porosityFraction = d.real();
        l.poreDiameter = d.real();
        l.species.resize(d.count(256));
        for (auto &s : l.species) {
            s.element = d.text();
            s.concentration = d.real();
            s.isotopes.resize(d.count(512));
            for (auto &i : s.isotopes) {
                auto mass = d.integer();
                if (mass > 10000)
                    throw std::runtime_error("invalid isotope mass");
                i.massNumber = static_cast<std::int32_t>(mass);
                (void)d.real(); // Reserved mass slot.
                i.fraction = d.real();
            }
        }
    }
    return layers;
}
inline ibeamcore::Sample sample(Decoder &d) {
    const auto count = d.count(10001);
    ibeamcore::Sample x;
    const bool has_foils = count == 10001;
    x.layers = decode_layers(d, has_foils ? d.count(10000) : count);
    if (has_foils) {
        x.foils.resize(d.count(1024));
        for (auto &foil : x.foils) {
            foil.measurement = d.text();
            foil.incidenceAngle = d.real();
            foil.layers = decode_layers(d, d.count(10000));
        }
    }
    x.validate();
    return x;
}
inline ibeamcore::Experiment experiment(Decoder &d) {
    ibeamcore::Experiment x;
    x.sample = sample(d);
    x.setup = setup(d);
    return x;
}
inline void encode(Encoder &e, const ibeamcore::ParameterTarget &t) {
    e.integer(t.index());
    std::visit(
        [&](const auto &v) {
            using T = std::decay_t<decltype(v)>;
            if constexpr (std::is_same_v<T, ibeamcore::LayerThickness>)
                e.integer(v.layer);
            else if constexpr (std::is_same_v<T, ibeamcore::SpeciesConcentration>) {
                e.integer(v.layer);
                e.text(v.element);
            } else
                e.text(v.measurement);
        },
        t);
}
inline ibeamcore::ParameterTarget target(Decoder &d) {
    switch (d.integer()) {
    case 0:
        return ibeamcore::LayerThickness{d.count(10000)};
    case 1: {
        auto n = d.count(10000);
        return ibeamcore::SpeciesConcentration{n, d.text()};
    }
    case 2:
        return ibeamcore::BeamEnergy{d.text()};
    case 3:
        return ibeamcore::BeamSpread{d.text()};
    case 4:
        return ibeamcore::CalibrationLinear{d.text()};
    case 5:
        return ibeamcore::CalibrationOffset{d.text()};
    case 6:
        return ibeamcore::CalibrationQuadratic{d.text()};
    case 7:
        return ibeamcore::DetectorResolution{d.text()};
    case 8:
        return ibeamcore::ParticlesSr{d.text()};
    case 9: return ibeamcore::IncidenceAngle{d.text()};
    case 10: return ibeamcore::ExitAngle{d.text()};
    case 11: return ibeamcore::ScatteringAngle{d.text()};
    default:
        throw std::runtime_error("unknown parameter target");
    }
}
inline void encode(Encoder &e, const ibeamcore::Spectrum &s) {
    e.text(s.measurement);
    e.reals(s.counts);
}
inline void spectrum_into(Decoder &d, ibeamcore::Spectrum &s) {
    s.measurement = d.text();
    d.reals_into(s.counts);
    ibeamcore::validate_counts(s.counts);
}
} // namespace ibeamcore::detail
