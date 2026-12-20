#include <ibeamsim/cross_section.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <numbers>
#include <numeric>
#include <stdexcept>

namespace ibeamsim {
bool DifferentialCrossSection::has_reaction_coverage(Ion projectile, Ion target, DetectedProduct detected,
                                                      double cosine, double, double) const {
    std::vector<ReactionChannel> channels;
    append_reactions(projectile,target,detected,cosine,channels);
    return !channels.empty();
}
namespace {
double square(double value) { return value * value; }

// Gauss-Legendre on [0, 1]. The turning-point substitution removes the
// square-root endpoint singularity before quadrature.
double scattering_integral(auto &&integrand) {
    constexpr std::array nodes{0.0950125098376374, 0.281603550779259, 0.458016777657227,
                               0.617876244402644, 0.755404408355003, 0.865631202387832,
                               0.944575023073233, 0.989400934991650};
    constexpr std::array weights{0.189450610455069, 0.182603415044924, 0.169156519395003,
                                 0.149595988816577, 0.124628971255534, 0.095158511682493,
                                 0.062253523938648, 0.027152459411754};
    double result = 0.;
    for (std::size_t i = 0; i < nodes.size(); ++i)
        result += weights[i] * (integrand((1. - nodes[i]) / 2.) + integrand((1. + nodes[i]) / 2.));
    return result / 2.;
}

double universal_potential(double radius, double reducedEnergy) {
    // Radius is in ZBL screening lengths and the potential is divided by E_CM.
    const double screening = 0.1818 * std::exp(-3.2 * radius) +
                             0.5099 * std::exp(-0.9423 * radius) +
                             0.2802 * std::exp(-0.4029 * radius) +
                             0.02817 * std::exp(-0.2016 * radius);
    return screening / (reducedEnergy * radius);
}

double universal_factor(double energyCM, double z1, double z2, double sineSquared) {
    constexpr double bohrRadiusFm = 52917.7210903;
    constexpr double coulombKeVFm = 1439.96455;
    const double screeningLength = 0.8853 * bohrRadiusFm / (std::pow(z1, 0.23) + std::pow(z2, 0.23));
    const double reducedEnergy = energyCM * screeningLength / (coulombKeVFm * z1 * z2);
    const auto potential = [&](double radius) { return universal_potential(radius, reducedEnergy); };
    double low = 0., high = 1.001 / reducedEnergy;
    for (int i = 0; i < 48; ++i) {
        const double radius = std::midpoint(low, high);
        if (potential(radius) > 1.)
            low = radius;
        else
            high = radius;
    }
    const double headOn = high;
    const double coulombScale = 4. * reducedEnergy * sineSquared;
    if (1. - sineSquared < 1e-7) {
        // At 180 degrees take the analytic b/sin(theta) limit.
        const double integral = scattering_integral([&](double t) {
            return 2. * t / std::sqrt(1. - potential(headOn / (1. - t * t)));
        });
        return square(coulombScale * headOn / (2. * integral));
    }

    const auto orbit = [&](double radius) {
        const double turnPotential = potential(radius);
        const double impactRatio = std::sqrt(std::max(0., 1. - turnPotential));
        const double angle = 4. * scattering_integral([&](double t) {
            const double u = 1. - t * t;
            const double freeRoot = t * std::sqrt(1. + u);
            const double drop = turnPotential - potential(radius / u);
            const double radialRoot = std::sqrt(square(impactRatio * freeRoot) + drop);
            // Subtract the free orbit in rationalized form at small angles.
            return t * drop / (freeRoot * radialRoot * (radialRoot + impactRatio * freeRoot));
        });
        return std::pair{angle, radius * impactRatio};
    };
    const double angle = 2. * std::asin(std::sqrt(sineSquared));
    low = headOn;
    high = headOn * 2. + std::sqrt((1. - sineSquared) / sineSquared) / (2. * reducedEnergy);
    for (int i = 0; i < 44; ++i) {
        const double radius = std::midpoint(low, high);
        if (orbit(radius).first > angle)
            low = radius;
        else
            high = radius;
    }
    const double radius = std::midpoint(low, high);
    const double delta = std::min(radius * 1e-5, (radius - headOn) * 1e-3);
    const auto [largerAngle, lowerImpact] = orbit(radius - delta);
    const auto [smallerAngle, upperImpact] = orbit(radius + delta);
    const double impact = radius * std::sqrt(1. - potential(radius));
    const double sine = 2. * std::sqrt(sineSquared * (1. - sineSquared));
    return square(coulombScale) * impact / sine *
           (upperImpact - lowerImpact) / (largerAngle - smallerAngle);
}

double universal_factor_lookup(double energyCM, int z1, int z2, double sineSquared) {
    // At fixed geometry the screening factor varies smoothly with energy.
    // Cache the expensive scattering integrals at log-spaced knots, then use
    // cubic interpolation. An exact evaluation remains available for point
    // queries and for energies beyond the lookup domain.
    constexpr int perOctave=16, firstOctave=-8, lastOctave=17;
    constexpr int knots=(lastOctave-firstOctave)*perOctave+1;
    const auto position=(std::log2(energyCM)-firstOctave)*perOctave;
    if (!(position>=1. && position<knots-2.))
        return universal_factor(energyCM,z1,z2,sineSquared);
    struct Grid {
        int projectile, target;
        double sine;
        std::array<double,knots> factors{};
    };
    thread_local std::vector<Grid> grids;
    thread_local std::size_t next=0;
    auto grid=std::find_if(grids.begin(),grids.end(),[&](const auto &entry) {
        return entry.projectile==z1 && entry.target==z2 && entry.sine==sineSquared;
    });
    if (grid==grids.end()) {
        constexpr std::size_t capacity=64;
        if (grids.size()<capacity) {
            grids.push_back({z1,z2,sineSquared});
            grid=std::prev(grids.end());
        } else {
            grid=grids.begin()+next;
            *grid=Grid{z1,z2,sineSquared};
            next=(next+1)%capacity;
        }
    }
    const auto factor=[&](int i) {
        auto &value=grid->factors[i];
        if (value==0.)
            value=universal_factor(std::exp2(firstOctave+static_cast<double>(i)/perOctave),z1,z2,sineSquared);
        return value;
    };
    const int i=static_cast<int>(position);
    const double t=position-i, a=factor(i-1), b=factor(i), c=factor(i+1), d=factor(i+2);
    const double interpolated=b+.5*t*(c-a+t*(2.*a-5.*b+4.*c-d+t*(3.*(b-c)+d-a)));
    return std::isfinite(interpolated) && interpolated>0. ? interpolated :
        universal_factor(energyCM,z1,z2,sineSquared);
}

double screening_factor(RutherfordScreening screening, DetectedProduct detected,
                        double energyCM, double z1, double z2, double sineSquared) {
    switch (screening) {
    case RutherfordScreening::none:
        return 1.;
    case RutherfordScreening::lecuyer:
        if (detected == DetectedProduct::first)
            return std::max(0., 1. - 0.04873 * z1 * std::pow(z2, 4. / 3.) / energyCM);
        [[fallthrough]]; // For recoil detection, use Andersen as in SIMNRA.
    case RutherfordScreening::andersen: {
        const double v = 0.04873 * z1 * z2 *
                         std::sqrt(std::pow(z1, 2. / 3.) + std::pow(z2, 2. / 3.)) / energyCM;
        return square((1. + v / 2.) / (1. + v + square(v / 2.) / sineSquared));
    }
    case RutherfordScreening::universal:
        return universal_factor(energyCM, z1, z2, sineSquared);
    }
    throw std::invalid_argument("invalid Rutherford screening model");
}

double rutherford_point(const CrossSectionQuery &q,bool useScreeningLookup) {
    if (!q.channel.elastic())
        throw std::invalid_argument("Rutherford requires an elastic channel");
    const double cmEnergy = q.energyKeV * q.channel.target.massU /
                            (q.channel.projectile.massU + q.channel.target.massU);
    const double orientation = q.detected == DetectedProduct::first ? 1 : -1;
    const double sineSquared = (1 - orientation * q.solution.detectedCmCosine) / 2;
    if (sineSquared <= 0)
        throw std::domain_error("forward Coulomb scattering is singular");
    const auto z1 = q.channel.projectile.atomicNumber;
    const auto z2 = q.channel.target.atomicNumber;
    const double amplitude = 1439.96455 * z1 * z2 / (4 * cmEnergy * sineSquared);
    const double screening=useScreeningLookup && q.screening==RutherfordScreening::universal
        ? universal_factor_lookup(cmEnergy,z1,z2,sineSquared)
        : screening_factor(q.screening,q.detected,cmEnergy,z1,z2,sineSquared);
    return 10 * amplitude * amplitude * q.solution.solidAngleJacobian * screening;
}
}

double RutherfordCrossSection::mb_per_sr(const CrossSectionQuery &q) const {
    return rutherford_point(q,false);
}

double RutherfordCrossSection::weighting_value(const CrossSectionQuery &q) const {
    return rutherford_point(q, true);
}

double RutherfordCrossSection::mean_mb_per_sr(const CrossSectionQuery &q, double lo, double hi) const {
    if (!(lo > 0 && hi > lo))
        return mb_per_sr(q);
    if (q.screening == RutherfordScreening::none)
        return mb_per_sr(q) * (q.energyKeV / lo) * (q.energyKeV / hi);
    auto point = q;
    const double center = std::midpoint(lo, hi);
    const double offset = (hi - lo) * std::sqrt(3. / 5.) / 2.;
    point.energyKeV = center - offset;
    const double low = rutherford_point(point,true);
    point.energyKeV = center + offset;
    const double high = rutherford_point(point,true);
    point.energyKeV = center;
    return (5. * (low + high) + 8. * rutherford_point(point,true)) / 18.;
}

std::string RutherfordCrossSection::provenance() const { return "rutherford"; }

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
    cumulativeArea_.resize(points_.size());
    for (std::size_t i = 1; i < points_.size(); ++i) {
        const auto &low = points_[i - 1];
        const auto &high = points_[i];
        const double width = high.energyKeV - low.energyKeV;
        const double change = std::abs(high.mbPerSr - low.mbPerSr);
        const double peak = std::max(low.mbPerSr, high.mbPerSr);
        const double variation = peak > 0 ? change * std::min(1., 2. / width) / peak : 0.;
        if (variation > 0.05)
            stepIntervals_.push_back({low.energyKeV, high.energyKeV, std::min(2., width / 2), variation});
        cumulativeArea_[i] = cumulativeArea_[i - 1] + segment_area(
            low.energyKeV, high.energyKeV, low.mbPerSr, (high.mbPerSr - low.mbPerSr) / width);
    }
}

double LabCrossSectionTable::segment_area(double lo, double hi, double value, double slope) const {
    const double width = hi - lo;
    if (units_ != CrossSectionUnits::rutherford_ratio)
        return width * (value + slope * width / 2);
    // Integrate the linear ratio times the Rutherford E^-2 factor.
    return value * (width / hi) / lo +
           slope * (std::log1p(width / lo) - width / hi);
}

std::size_t LabCrossSectionTable::knot_at_or_above(double energy, std::size_t *hint) const {
    if (hint) {
        auto index = std::min(*hint, points_.size() - 1);
        // Nearby descending queries usually stay in the bracket or move by
        // a few knots. Bound this walk for gaps and non-monotonic queries.
        for (int step = 0; step < 4; ++step) {
            if (energy > points_[index].energyKeV)
                break;
            if (index == 0 || energy > points_[index - 1].energyKeV)
                return *hint = index;
            --index;
        }
    }
    const auto high = std::lower_bound(points_.begin(), points_.end(), energy,
                                       [](const auto &point, double value) { return point.energyKeV < value; });
    const auto index = static_cast<std::size_t>(high - points_.begin());
    if (hint)
        *hint = index;
    return index;
}

double LabCrossSectionTable::area_to(double energy, std::size_t *hint) const {
    const auto index = knot_at_or_above(energy, hint);
    const auto hi = points_.begin() + index;
    if (hi == points_.begin() || hi->energyKeV == energy)
        return cumulativeArea_[index];
    const auto &lo = *(hi - 1);
    return cumulativeArea_[index - 1] + segment_area(lo.energyKeV, energy, lo.mbPerSr,
        (hi->mbPerSr - lo.mbPerSr) / (hi->energyKeV - lo.energyKeV));
}

double LabCrossSectionTable::mb_per_sr(const CrossSectionQuery &q) const {
    return mean_mb_per_sr(q, q.energyKeV, q.energyKeV);
}

double LabCrossSectionTable::mean_mb_per_sr(const CrossSectionQuery &q, double lo, double hi) const {
    return evaluate(q, lo, hi, nullptr);
}

double LabCrossSectionTable::ordered_mb_per_sr(const CrossSectionQuery &q, double lo, double hi,
                                               CrossSectionCursor &cursor) const {
    cursor.select(this);
    return evaluate(q, lo, hi, &cursor);
}

double LabCrossSectionTable::evaluate(const CrossSectionQuery &q, double lo, double hi,
                                     CrossSectionCursor *cursor) const {
    if (q.channel.projectile != channel_.projectile || q.channel.target != channel_.target ||
        q.channel.first != channel_.first || q.channel.second != channel_.second ||
        q.channel.qKeV != channel_.qKeV || q.detected != detected_ ||
        (units_ != CrossSectionUnits::total_isotropic_cm && std::abs(q.labCosine - cosine_) > 1e-10) ||
        !std::isfinite(q.energyKeV) || q.energyKeV < points_.front().energyKeV ||
        q.energyKeV > points_.back().energyKeV)
        throw std::out_of_range("lab cross-section table does not cover this collision");
    if (units_ != CrossSectionUnits::total_isotropic_cm) {
        const auto branches = q.branchCount ? q.branchCount
            : two_body(q.channel, q.detected, q.energyKeV, q.labCosine).size;
        if (branches != 1)
            throw std::domain_error("lab cross-section table requires a unique kinematic branch");
    }
    const auto solidAngleFactor = units_ == CrossSectionUnits::total_isotropic_cm
        ? q.solution.solidAngleJacobian/(4.*std::numbers::pi) : 1.;
    auto normalization = q;
    normalization.screening = RutherfordScreening::none;
    if (hi - lo > (units_ == CrossSectionUnits::mb_per_sr ? 1e-5 : 0.25)) {
        const double area = area_to(std::min(hi, points_.back().energyKeV), cursor ? &cursor->upper_ : nullptr) -
                            area_to(std::max(lo, points_.front().energyKeV), cursor ? &cursor->lower_ : nullptr);
        const double average = std::max(0., area / (hi - lo));
        return units_ == CrossSectionUnits::rutherford_ratio
            ? average * q.energyKeV * q.energyKeV * RutherfordCrossSection{}.mb_per_sr(normalization)
            : average*solidAngleFactor;
    }
    double value=tabulated_value(q.energyKeV, cursor ? &cursor->point_ : nullptr);
    if (units_ == CrossSectionUnits::rutherford_ratio)
        value *= RutherfordCrossSection{}.mb_per_sr(normalization);
    return value*solidAngleFactor;
}

double LabCrossSectionTable::tabulated_value(double energyKeV) const {
    return tabulated_value(energyKeV, nullptr);
}

double LabCrossSectionTable::ordered_tabulated_value(double energyKeV, CrossSectionCursor &cursor) const {
    cursor.select(this);
    return tabulated_value(energyKeV, &cursor.point_);
}

double LabCrossSectionTable::tabulated_value(double energyKeV, std::size_t *hint) const {
    if (!std::isfinite(energyKeV) || energyKeV<points_.front().energyKeV || energyKeV>points_.back().energyKeV)
        throw std::out_of_range("energy is outside the tabulated range");
    const auto high = points_.begin() + knot_at_or_above(energyKeV, hint);
    double value = high->mbPerSr;
    if (high != points_.begin() && high->energyKeV != energyKeV) {
        const auto &low = *(high - 1);
        value = std::lerp(low.mbPerSr, value,
                          (energyKeV - low.energyKeV) / (high->energyKeV - low.energyKeV));
    }
    return value;
}

bool LabCrossSectionTable::covers(const CrossSectionQuery &q) const {
    return q.channel == channel_ && q.detected == detected_ &&
        (units_ == CrossSectionUnits::total_isotropic_cm || std::abs(q.labCosine - cosine_) <= 1e-10) &&
        q.energyKeV >= points_.front().energyKeV && q.energyKeV <= points_.back().energyKeV;
}

const LabCrossSectionTable *LabCrossSectionTable::linear_ordinate_table(const CrossSectionQuery &q) const {
    return units_ != CrossSectionUnits::total_isotropic_cm && q.branchCount == 1 && covers(q) ? this : nullptr;
}

void LabCrossSectionTable::append_knots(double lower, double upper, std::vector<double> &knots) const {
    for (const auto &point : points_)
        if (point.energyKeV >= lower && point.energyKeV <= upper)
            knots.push_back(point.energyKeV);
}

void LabCrossSectionTable::append_weighting_knots(const ReactionChannel &channel, DetectedProduct detected,
                                                double cosine, std::vector<double> &knots) const {
    if (channel == channel_ && detected == detected_ &&
        (units_ == CrossSectionUnits::total_isotropic_cm || std::abs(cosine - cosine_) <= 1e-10))
        append_knots(points_.front().energyKeV, points_.back().energyKeV, knots);
}

void LabCrossSectionTable::append_step_intervals(const ReactionChannel &channel,
                                                 DetectedProduct detected, double cosine,
                                                 std::vector<CrossSectionStepInterval> &intervals) const {
    if (channel.projectile == channel_.projectile && channel.target == channel_.target &&
        channel.first == channel_.first && channel.second == channel_.second &&
        channel.qKeV == channel_.qKeV && detected == detected_ &&
        (units_ == CrossSectionUnits::total_isotropic_cm || std::abs(cosine - cosine_) <= 1e-10))
        intervals.insert(intervals.end(), stepIntervals_.begin(), stepIntervals_.end());
}

std::string LabCrossSectionTable::provenance() const { return source_; }
}
