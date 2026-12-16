#include <ibeamsim/cross_section.h>
#include <algorithm>
#include <cmath>
#include <numbers>
#include <stdexcept>

namespace ibeamsim {
double RutherfordCrossSection::mb_per_sr(const CrossSectionQuery &q) const {
    if (!q.channel.elastic())
        throw std::invalid_argument("Rutherford requires an elastic channel");
    const double cmEnergy = q.energyKeV * q.channel.target.massU /
                            (q.channel.projectile.massU + q.channel.target.massU);
    const double orientation = q.detected == DetectedProduct::first ? 1 : -1;
    const double sineSquared = (1 - orientation * q.solution.detectedCmCosine) / 2;
    if (sineSquared <= 0)
        throw std::domain_error("forward Coulomb scattering is singular");
    // e²/(4 pi epsilon0) in keV fm. One fm² equals 10 mb.
    const double amplitude = 1439.96455 * q.channel.projectile.atomicNumber *
                             q.channel.target.atomicNumber / (4 * cmEnergy * sineSquared);
    return 10 * amplitude * amplitude * q.solution.solidAngleJacobian;
}

std::string RutherfordCrossSection::provenance() const { return "rutherford-unscreened"; }

LabCrossSectionTable::LabCrossSectionTable(ReactionChannel channel, DetectedProduct detected,
                                           double degrees, std::vector<CrossSectionPoint> points,
                                           std::string source, CrossSectionUnits units)
    : channel_(channel), detected_(detected), cosine_(std::cos(degrees * std::numbers::pi / 180)),
      points_(std::move(points)), source_(std::move(source)), units_(units) {
    if (!(degrees >= 0 && degrees <= 180) || points_.empty() || source_.empty())
        throw std::invalid_argument("invalid cross-section table metadata");
    double previous = 0;
    for (const auto &point : points_) {
        if (!(point.energyKeV > previous) || !std::isfinite(point.energyKeV) ||
            !(point.mbPerSr >= 0) || !std::isfinite(point.mbPerSr))
            throw std::invalid_argument("invalid cross-section table point");
        previous = point.energyKeV;
    }
}

double LabCrossSectionTable::mb_per_sr(const CrossSectionQuery &q) const {
    if (q.channel.projectile != channel_.projectile || q.channel.target != channel_.target ||
        q.channel.first != channel_.first || q.channel.second != channel_.second ||
        q.channel.qKeV != channel_.qKeV || q.detected != detected_ ||
        std::abs(q.labCosine - cosine_) > 1e-10 ||
        !std::isfinite(q.energyKeV) || q.energyKeV < points_.front().energyKeV ||
        q.energyKeV > points_.back().energyKeV)
        throw std::out_of_range("lab cross-section table does not cover this collision");
    if (two_body(q.channel, q.detected, q.energyKeV, q.labCosine).size != 1)
        throw std::domain_error("lab cross-section table requires a unique kinematic branch");
    const auto high = std::lower_bound(points_.begin(), points_.end(), q.energyKeV,
                                      [](const auto &p, double e) { return p.energyKeV < e; });
    double value = high->mbPerSr;
    if (high != points_.begin() && high->energyKeV != q.energyKeV) {
        const auto &low = *(high - 1);
        value = std::lerp(low.mbPerSr, value,
                          (q.energyKeV - low.energyKeV) / (high->energyKeV - low.energyKeV));
    }
    if (units_ == CrossSectionUnits::rutherford_ratio)
        value *= RutherfordCrossSection{}.mb_per_sr(q);
    return value;
}

std::string LabCrossSectionTable::provenance() const { return source_; }
}
