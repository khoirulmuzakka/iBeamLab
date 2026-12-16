#include <ibeamsim/kinematics.h>
#include <ibeamcore/isotopes.h>

#include <algorithm>
#include <charconv>
#include <cmath>
#include <stdexcept>

namespace ibeamsim {
Ion ion(std::string_view element, int massNumber) {
    for (const auto &isotope : ibeamcore::isotope_data(element))
        if (isotope.massNumber == massNumber)
            return {ibeamcore::atomic_number(element), massNumber, isotope.exactMass};
    throw std::invalid_argument("unsupported isotope for " + std::string(element));
}

Ion ion(std::string_view particle) {
    if (particle == "H")
        return ion("H", 1);
    if (particle == "D")
        return ion("H", 2);
    if (particle == "T")
        return ion("H", 3);
    int mass = 0;
    const auto end = particle.data() + particle.size();
    const auto [element, error] = std::from_chars(particle.data(), end, mass);
    if (error != std::errc{} || element == end)
        throw std::invalid_argument("beam particle must specify an isotope, for example 4He");
    return ion(std::string_view(element, end), mass);
}

KinematicSolutions two_body(const ReactionChannel &channel, DetectedProduct detected,
                             double energy, double cosine) {
    if (!(energy > 0) || !std::isfinite(energy) || std::abs(cosine) > 1 ||
        !std::isfinite(cosine))
        throw std::invalid_argument("invalid collision energy or angle");
    const double m = channel.projectile.massU;
    const double a = (detected == DetectedProduct::first ? channel.first : channel.second).massU;
    const double b = (detected == DetectedProduct::first ? channel.second : channel.first).massU;
    if (!(m > 0 && a > 0 && b > 0) || !std::isfinite(m + a + b) ||
        !std::isfinite(channel.qKeV))
        throw std::invalid_argument("invalid two-body reaction masses or Q-value");
    const double incomingMomentum = std::sqrt(2 * m * energy);
    const double available = energy + channel.qKeV -
                             incomingMomentum * incomingMomentum / (2 * (a + b));
    KinematicSolutions result;
    if (available <= 0)
        return result;
    const double cm = std::sqrt(2 * (a * b / (a + b)) * available);
    const double shift = incomingMomentum * a / (a + b);
    const double discriminant = cm * cm - shift * shift * (1 - cosine * cosine);
    if (discriminant < 0)
        return result;
    const double root = std::sqrt(discriminant);
    for (const double sign : {1., -1.}) {
        if (sign < 0 && root == 0)
            break;
        const double lab = shift * cosine + sign * root;
        if (lab <= cm * 1e-12)
            continue;
        const double cmCosine = std::clamp((lab * cosine - shift) / cm, -1., 1.);
        if (root == 0)
            throw std::domain_error("kinematic turning point requires finite detector acceptance");
        const double outgoing = lab * lab / (2 * a);
        const double derivative = channel.elastic()
            ? outgoing / energy
            : (lab / a) * (1 - m / b + m / incomingMomentum * lab * cosine / b) /
                  (lab / a + (lab - incomingMomentum * cosine) / b);
        result.values[result.size++] = {outgoing, cmCosine, lab * lab / (cm * root), derivative};
    }
    return result;
}
}
