#include <ibeamsim/r33.h>
#include <ibeamcore/isotopes.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <fstream>
#include <locale>
#include <map>
#include <numbers>
#include <regex>
#include <sstream>
#include <stdexcept>

namespace ibeamsim {
namespace {
std::string trim(std::string_view text) {
    const auto first = text.find_first_not_of(" \t\r");
    if (first == std::string_view::npos)
        return {};
    return std::string(text.substr(first, text.find_last_not_of(" \t\r") - first + 1));
}

std::string lower(std::string text) {
    for (auto &character : text)
        character = static_cast<char>(std::tolower(static_cast<unsigned char>(character)));
    return text;
}

std::vector<double> numbers(std::string text) {
    std::replace(text.begin(), text.end(), ',', ' ');
    std::istringstream input(text);
    input.imbue(std::locale::classic());
    std::vector<double> result;
    for (std::string token; input >> token;) {
        std::istringstream value(token);
        value.imbue(std::locale::classic());
        double number;
        if (!(value >> number) || !value.eof() || !std::isfinite(number))
            throw std::invalid_argument("invalid numeric field: " + token);
        result.push_back(number);
    }
    return result;
}

Ion reaction_ion(const std::string &name) {
    if (name == "p") return ion("1H");
    if (name == "d") return ion("2H");
    if (name == "t") return ion("3H");
    if (name == "a") return ion("4He");
    if (name == "n" || name == "nn" || name == "1n") return {0,1,1.00866491595};
    try {
        return ion(name);
    } catch (const std::invalid_argument &) {
        throw std::invalid_argument("unsupported particle '"+name+"' in R33 reaction; a two-body branch requires identified products");
    }
}

struct R33Table {
    ReactionChannel channel;
    double angle;
    std::string notation;
    std::vector<CrossSectionPoint> points;
    CrossSectionUnits units;
    int year = 0;
    R33DataKind kind = R33DataKind::differential;
    std::string naturalElement;
    std::vector<ibeamcore::Isotope> composition;
    int enrichedMassNumber = 0;
    std::string sourceNotation;
};

const std::regex reactionPattern(
    R"(^([0-9]*[A-Za-z]+)\s*\(\s*([0-9]*[A-Za-z]+)\s*,\s*([0-9]*[A-Za-z]+)([0-9]*)\s*\)\s*([0-9]*[A-Za-z]+)$)");

std::string target_name(std::string name) {
    if (name=="p" || name=="H") return "1H";
    if (name=="d" || name=="D") return "2H";
    if (name=="t" || name=="T") return "3H";
    if (name=="a") return "4He";
    if (name=="nn" || name=="1n") return "n";
    if (name.starts_with("nat"))
        return name;
    if (name.ends_with("nat") && name.size()>3)
        return "nat"+name.substr(0,name.size()-3);
    if (!name.empty() && std::isupper(static_cast<unsigned char>(name.front())) &&
        std::none_of(name.begin(),name.end(),[](unsigned char ch){return std::isdigit(ch);}))
        return "nat"+name;
    return name;
}

std::string particle_name(const std::string &name) {
    if (name == "1H" || name == "H") return "p";
    if (name == "2H" || name == "D") return "d";
    if (name == "3H" || name == "T") return "t";
    if (name == "4He") return "a";
    if (name == "1n" || name == "nn") return "n";
    return name;
}

int publication_year(const std::map<std::string,std::string> &headers) {
    static const std::regex yearPattern(R"(\b(18[0-9]{2}|19[0-9]{2}|20[0-9]{2})\b)");
    static const std::regex citationYear(R"(\(\s*(18[0-9]{2}|19[0-9]{2}|20[0-9]{2})\s*\))");
    for (const auto key : {"year","publication year","publication date","source","reference","citation"}) {
        const auto field=headers.find(key);
        std::smatch match;
        if (field!=headers.end() && (std::regex_search(field->second,match,citationYear) ||
                                     std::regex_search(field->second,match,yearPattern)))
            return std::stoi(match[1].str());
    }
    return 0;
}

constexpr double cosineTolerance = 1e-10;

bool mixture_elastic(R33DataKind kind) {
    return kind==R33DataKind::natural_elastic || kind==R33DataKind::estimated_enriched_elastic;
}

std::string reaction_key(std::string text) {
    std::erase_if(text, [](unsigned char ch) { return std::isspace(ch); });
    return lower(std::move(text));
}

R33Table read_table(const std::filesystem::path &file) {
    std::ifstream input(file);
    if (!input)
        throw std::runtime_error("cannot open file");

    std::map<std::string, std::string> headers;
    std::vector<CrossSectionPoint> points;
    bool in_data = false;
    for (std::string line; std::getline(input, line);) {
        if (line.starts_with("\xEF\xBB\xBF"))
            line.erase(0, 3);
        line = trim(line);
        if (line.empty() || line.starts_with('#'))
            continue;
        if (lower(line) == "enddata:" || lower(line) == "enddata")
            break;
        if (!in_data && lower(line) == "data") {
            in_data = true;
            continue;
        }
        if (in_data) {
            const auto row = numbers(line);
            if (row.size() != 4)
                throw std::invalid_argument("expected four numbers in each data row");
            points.push_back({row[0], row[2]});
            continue;
        }
        const auto colon = line.find(':');
        if (colon == std::string::npos)
            continue;
        const auto key = lower(trim(line.substr(0, colon)));
        in_data = key == "data";
        headers[key] = trim(line.substr(colon + 1));
    }
    if (input.bad())
        throw std::runtime_error("failed while reading file");
    if (!in_data || points.size() < 2)
        throw std::invalid_argument("expected at least two points in the Data block");
    if (!headers["version"].empty() && lower(headers["version"]) != "r33")
        throw std::invalid_argument("unsupported R33 version");
    if (lower(headers["distribution"]) != "energy")
        throw std::invalid_argument("expected an Energy distribution");
    const auto units = lower(headers["units"]);
    bool total=units=="tot" || reaction_key(headers["x4reaction"]).find(",,sig")!=std::string::npos;
    for (const auto key : {"type","cross section type","cross-section type","quantity"}) {
        const auto description=lower(headers[key]);
        if (description.find("total")!=std::string::npos || description.find("integrated")!=std::string::npos)
            total=true;
    }
    if ((!units.empty() && units!="mb" && units!="mb/sr" && units!="rr" && units!="tot") ||
        (total && (units=="mb/sr" || units=="rr")))
        throw std::invalid_argument("unsupported or inconsistent cross-section units");
    const auto theta = numbers(headers["theta"]);
    if (!total && theta.size()!=1)
        throw std::invalid_argument("expected one laboratory angle in Theta for differential data");
    const auto energyFactors = numbers(headers["enfactors"]);
    const auto sigmaFactors = numbers(headers["sigfactors"]);
    if ((!energyFactors.empty() && (energyFactors.front() != 1 ||
                                   (energyFactors.size() > 2 && energyFactors[2] != 0))) ||
        (!sigmaFactors.empty() && sigmaFactors.front() != 1))
        throw std::invalid_argument("non-identity energy or cross-section scaling is unsupported");

    // The target and residual identify individual isotopes. A numeric
    // suffix on the ejectile selects one branch with the declared Q-value.
    std::smatch match;
    const auto &reactionNotation = headers["reaction"];
    if (!std::regex_match(reactionNotation, match, reactionPattern))
        throw std::invalid_argument("expected an identified single-branch two-body reaction; inclusive data need branch yields");
    const auto targetName=target_name(match[1].str()), residualName=target_name(match[5].str());
    const bool naturalTarget=targetName.starts_with("nat");
    if ((!naturalTarget && residualName.starts_with("nat")) ||
        lower(match[3].str())=="x" || lower(match[5].str())=="x")
        throw std::invalid_argument("inclusive data need branching fractions and identified two-body products");
    const auto composition=lower(headers["composition"]);
    const bool naturalComposition=composition=="natural";
    const bool enrichedComposition=composition=="enriched up to 99%";
    if (!composition.empty() && !naturalComposition && !enrichedComposition)
        throw std::invalid_argument("a custom-composition mixture requires a declared mixture model");
    if (naturalTarget && enrichedComposition)
        throw std::invalid_argument("enriched composition requires an isotope-specific target");
    const auto elementStart=naturalTarget ? std::size_t{} : targetName.find_first_not_of("0123456789");
    const auto element=naturalTarget ? targetName.substr(3) :
        elementStart==std::string::npos ? std::string{} : targetName.substr(elementStart);
    const auto abundances=element.empty() ? std::span<const ibeamcore::Isotope>{} :
        ibeamcore::natural_isotopes(element);
    if (naturalTarget && (abundances.empty() || total || residualName!=targetName))
        throw std::invalid_argument("natural-target fallback supports identified differential elastic scattering only");
    const Ion target=naturalTarget ? ion(element,abundances.front().massNumber) : reaction_ion(targetName);
    const Ion projectile = reaction_ion(match[2].str());
    const auto qValues = numbers(headers["qvalue"]);
    const Ion ejectile = reaction_ion(match[3].str());
    const Ion rawResidual=naturalTarget ? target : reaction_ion(residualName);
    const ReactionChannel rawChannel{projectile,target,ejectile,rawResidual,
                                     qValues.empty() ? 0 : qValues.front()};
    if (naturalTarget && !rawChannel.elastic())
        throw std::invalid_argument("natural-target nonelastic spectra need isotope-resolved branches and yields");
    auto kind=total ? R33DataKind::total :
        naturalTarget ? R33DataKind::natural_elastic : R33DataKind::differential;
    auto tableComposition=std::vector<ibeamcore::Isotope>{};
    int enrichedMassNumber=0;
    auto notation=std::string(headers["reaction"]);
    auto channel=rawChannel;
    std::string naturalElement=naturalTarget ? element : std::string{};
    if (naturalTarget)
        tableComposition.assign(abundances.begin(),abundances.end());
    if (naturalComposition && rawChannel.elastic() && !naturalTarget) {
        if (total || residualName!=targetName ||
            std::none_of(abundances.begin(),abundances.end(),[&](const auto &isotope) {
                return isotope.massNumber==target.massNumber && isotope.fraction>0.;
            }))
            throw std::invalid_argument("natural elastic composition must identify a naturally occurring isotope");
        kind=R33DataKind::natural_elastic;
        tableComposition.assign(abundances.begin(),abundances.end());
        naturalElement=element;
    } else if (enrichedComposition) {
        if (total || !rawChannel.elastic() || residualName!=targetName)
            throw std::invalid_argument("enriched composition estimates are supported for elastic isotope-specific data");
        const auto enriched=std::find_if(abundances.begin(),abundances.end(),[&](const auto &isotope) {
            return isotope.massNumber==target.massNumber;
        });
        if (enriched==abundances.end() || !(1.-enriched->fraction>0.))
            throw std::invalid_argument("enriched isotope is absent from the natural isotope reference");
        tableComposition.reserve(abundances.size());
        for (const auto &isotope:abundances)
            tableComposition.push_back({isotope.massNumber,isotope.massNumber==target.massNumber
                ? .99 : .01*isotope.fraction/(1.-enriched->fraction)});
        kind=R33DataKind::estimated_enriched_elastic;
        enrichedMassNumber=target.massNumber;
        naturalElement=element;
    }
    if (mixture_elastic(kind)) {
        const auto mixtureTarget=ion(element,abundances.front().massNumber);
        channel=ReactionChannel{projectile,mixtureTarget,projectile,mixtureTarget,
                                qValues.empty() ? 0. : qValues.front()};
        notation="nat"+element+"("+match[2].str()+","+match[3].str()+match[4].str()+")nat"+element;
    }
    if ((!channel.elastic() && qValues.empty()) ||
        (!qValues.empty() && std::any_of(qValues.begin() + 1, qValues.end(),
                                         [](double q) { return q != 0; })))
        throw std::invalid_argument("expected one Q-value for this reaction branch");
    if (projectile.atomicNumber + channel.target.atomicNumber != channel.first.atomicNumber + channel.second.atomicNumber ||
        projectile.massNumber + channel.target.massNumber != channel.first.massNumber + channel.second.massNumber)
        throw std::invalid_argument("reaction does not conserve charge and mass number");
    if (units == "rr" && !channel.elastic())
        throw std::invalid_argument("Rutherford ratios require elastic scattering");

    const auto zeds = numbers(headers["zeds"]);
    const auto masses = numbers(headers["masses"]);
    if (!zeds.empty() && zeds != std::vector<double>{double(projectile.atomicNumber),
            double(target.atomicNumber), double(ejectile.atomicNumber), double(rawResidual.atomicNumber)})
        throw std::invalid_argument("Zeds disagree with Reaction");
    if (!masses.empty() && (masses.size() != 4 || std::round(masses[0]) != projectile.massNumber ||
        (!mixture_elastic(kind) && std::round(masses[1]) != target.massNumber) ||
        std::round(masses[2]) != ejectile.massNumber ||
        (!mixture_elastic(kind) && std::round(masses[3]) != rawResidual.massNumber)))
        throw std::invalid_argument("Masses disagree with Reaction");

    R33Table result{channel,total ? 0. : theta.front(),std::move(notation),std::move(points),
        total ? CrossSectionUnits::total_isotropic_cm :
            units=="rr" ? CrossSectionUnits::rutherford_ratio : CrossSectionUnits::mb_per_sr,
        publication_year(headers),kind,std::move(naturalElement)};
    result.composition=std::move(tableComposition);
    result.enrichedMassNumber=enrichedMassNumber;
    result.sourceNotation=reactionNotation;
    return result;
}
}

std::string canonical_r33_reaction(std::string_view reaction) {
    auto text = std::string(reaction);
    std::erase_if(text, [](unsigned char ch) { return std::isspace(ch); });
    std::smatch match;
    if (!std::regex_match(text,match,reactionPattern))
        throw std::invalid_argument("Invalid isotope-specific reaction notation: "+text);
    const auto incoming=particle_name(match[2].str()), outgoing=particle_name(match[3].str());
    auto branch=match[4].str();
    const auto target=target_name(match[1].str()), residual=target_name(match[5].str());
    if (incoming==outgoing && target==residual && branch=="0")
        branch.clear();
    return target+"("+incoming+","+outgoing+branch+")"+residual;
}

R33Metadata inspect_r33(const std::filesystem::path &file) {
    auto table = read_table(file);
    const auto minimum = table.points.front().energyKeV;
    const auto maximum = table.points.back().energyKeV;
    (void)LabCrossSectionTable(table.channel, DetectedProduct::first, table.angle,
                              std::move(table.points), file.generic_string(), table.units);
    return {table.channel, canonical_r33_reaction(table.notation), table.angle, minimum, maximum,
            table.year,table.kind,std::move(table.naturalElement),table.enrichedMassNumber};
}

bool R33CrossSection::Entry::matches(const ReactionChannel &candidate, DetectedProduct detected,
                                     double labCosine) const {
    return detected == DetectedProduct::first &&
        (mixture_elastic(kind) ? candidate.elastic() && channel.projectile==candidate.projectile &&
            channel.target.atomicNumber==candidate.target.atomicNumber : channel==candidate) &&
        (kind==R33DataKind::total || std::abs(cosine-labCosine)<=cosineTolerance);
}

std::string R33CrossSection::Entry::description() const {
    return reaction+" ["+std::to_string(minimumKeV)+", "+std::to_string(maximumKeV)+
        "] keV in "+source;
}

R33CrossSection::R33CrossSection(const std::vector<std::filesystem::path> &files)
    : R33CrossSection([&] {
          std::vector<R33Selection> selections;
          selections.reserve(files.size());
          for (const auto &file : files) {
              R33Selection selection;
              selection.file = file;
              selections.push_back(std::move(selection));
          }
          return selections;
      }()) {}

R33CrossSection::R33CrossSection(const std::vector<R33Selection> &selections) {
    if (selections.empty())
        throw std::invalid_argument("at least one R33 file is required");
    tables_.reserve(selections.size());
    std::map<std::string, ReactionChannel> namedChannels;
    for (const auto &selection : selections) {
        const auto &file = selection.file;
        try {
            const bool rutherford = file == "default_rbs";
            if (rutherford && (!selection.projectile || !selection.target || !selection.labAngleDegrees ||
                               !selection.minimumKeV || !selection.maximumKeV || selection.elastic == false))
                throw std::invalid_argument("default_rbs requires an elastic channel, lab angle and both energy bounds");
            auto loaded = rutherford
                ? R33Table{{*selection.projectile, *selection.target, *selection.projectile, *selection.target},
                           *selection.labAngleDegrees, selection.reaction, {}, CrossSectionUnits::mb_per_sr}
                : read_table(file);
            if (loaded.kind==R33DataKind::total && !selection.assumeIsotropicCM)
                throw std::invalid_argument("angle-integrated data require explicit opt-in to isotropic CM conversion");
            if (!rutherford) {
                const auto canonical=canonical_r33_reaction(loaded.notation);
                const auto key = selection.reaction.empty() ? reaction_key(loaded.notation) : canonical;
                const auto selectedReaction=selection.reaction.empty()
                    ? canonical : canonical_r33_reaction(selection.reaction);
                const bool matchesSource=mixture_elastic(loaded.kind) &&
                    selectedReaction==canonical_r33_reaction(loaded.sourceNotation);
                if (!selection.reaction.empty() && selectedReaction != canonical && !matchesSource)
                    throw std::invalid_argument("Reaction header does not match the project channel name");
                // A named branch has one kinematics definition even when sources round Q differently.
                const auto [channel, inserted] = namedChannels.try_emplace(key, loaded.channel);
                if (!inserted)
                    loaded.channel.qKeV = channel->second.qKeV;
            }
            if ((selection.projectile && loaded.channel.projectile != *selection.projectile) ||
                (selection.target && (mixture_elastic(loaded.kind)
                    ? loaded.channel.target.atomicNumber!=selection.target->atomicNumber
                    : loaded.channel.target!=*selection.target)) ||
                (selection.elastic && loaded.channel.elastic() != *selection.elastic))
                throw std::invalid_argument("reaction does not match the project selection");
            const auto angle=selection.useDetectorAngle && loaded.kind!=R33DataKind::total
                ? selection.labAngleDegrees.value_or(loaded.angle) : loaded.angle;
            const double cosine = std::cos(angle * std::numbers::pi / 180);
            if (selection.labAngleDegrees && !(*selection.labAngleDegrees>=0. && *selection.labAngleDegrees<=180.))
                throw std::invalid_argument("detector laboratory angle must be between 0 and 180 degrees");
            if (!(loaded.angle >= 0 && loaded.angle <= 180 && angle >= 0 && angle <= 180) ||
                (loaded.kind!=R33DataKind::total && selection.labAngleDegrees &&
                 std::abs(cosine-std::cos(*selection.labAngleDegrees*std::numbers::pi/180))>cosineTolerance))
                throw std::invalid_argument("source laboratory angle "+std::to_string(loaded.angle)+
                    "° differs from the detector angle; select explicit angle reuse to proceed");
            const double fileMin = rutherford ? *selection.minimumKeV : loaded.points.front().energyKeV;
            const double fileMax = rutherford ? *selection.maximumKeV : loaded.points.back().energyKeV;
            const auto lower = selection.minimumKeV.value_or(fileMin);
            const auto upper = selection.maximumKeV.value_or(fileMax);
            if (!(lower >= 0 && upper > lower && std::isfinite(upper)))
                throw std::invalid_argument("invalid selected energy interval");
            const auto minimum = std::max(lower, fileMin);
            const auto maximum = std::min(upper, fileMax);
            if (minimum >= maximum)
                throw std::invalid_argument("selected energy interval does not intersect the file's coverage");
            for (const auto &entry : tables_) {
                const bool mixture=mixture_elastic(entry.kind);
                const bool sameTarget=mixture
                    ? mixture_elastic(loaded.kind) && entry.naturalElement==loaded.naturalElement &&
                        entry.channel.projectile==loaded.channel.projectile
                    : !mixture_elastic(loaded.kind) && entry.channel==loaded.channel;
                if (sameTarget &&
                    (entry.kind==R33DataKind::total || loaded.kind==R33DataKind::total ||
                        std::abs(entry.cosine - cosine) <= 2 * cosineTolerance) &&
                    std::max(entry.selectedMinimumKeV, lower) < std::min(entry.selectedMaximumKeV, upper))
                    throw std::invalid_argument("overlapping incoming-energy ranges for "+loaded.notation+
                        " ["+std::to_string(lower)+", "+std::to_string(upper)+"] keV with "+entry.description());
            }
            Entry entry{};
            entry.channel=loaded.channel;
            entry.cosine=cosine;
            entry.minimumKeV=minimum;
            entry.maximumKeV=maximum;
            entry.selectedMinimumKeV=lower;
            entry.selectedMaximumKeV=upper;
            entry.kind=loaded.kind;
            entry.units=loaded.units;
            entry.reaction=loaded.notation;
            entry.source=file.generic_string();
            entry.sourceAngle=loaded.angle;
            hasApproximations_ |= loaded.kind!=R33DataKind::differential ||
                (!rutherford && std::abs(std::cos(loaded.angle*std::numbers::pi/180.)-cosine)>cosineTolerance);
            entry.naturalElement=std::move(loaded.naturalElement);
            entry.composition=std::move(loaded.composition);
            entry.enrichedMassNumber=loaded.enrichedMassNumber;
            if (mixture_elastic(entry.kind) && entry.units==CrossSectionUnits::mb_per_sr) {
                constexpr auto detected=DetectedProduct::first;
                const auto projectile=entry.channel.projectile;
                for (const auto &isotope:entry.composition) {
                    if (isotope.fraction<=0.)
                        continue;
                    const auto target=ion(entry.naturalElement,isotope.massNumber);
                    const ReactionChannel channel{projectile,target,projectile,target};
                    const auto solutions=two_body(channel,detected,1.,cosine);
                    for (const auto &solution:solutions)
                        entry.mixtureRutherfordAtOne+=isotope.fraction*RutherfordCrossSection{}.mb_per_sr(
                            {channel,detected,1.,cosine,solution,solutions.size});
                }
                if (!(entry.mixtureRutherfordAtOne>0.) || !std::isfinite(entry.mixtureRutherfordAtOne))
                    throw std::invalid_argument("mixture table has no finite Rutherford normalization at the applied angle");
            }
            if (!rutherford)
                entry.table.emplace(loaded.channel, DetectedProduct::first, angle,
                                    std::move(loaded.points), file.generic_string(), loaded.units);
            tables_.push_back(std::move(entry));
        } catch (const std::exception &error) {
            throw std::runtime_error("R33 " + file.generic_string() + ": " + error.what());
        }
    }
    std::sort(tables_.begin(), tables_.end(), [](const Entry &a, const Entry &b) {
        return a.minimumKeV > b.minimumKeV;
    });
    for (std::size_t i = 0; i < tables_.size(); ++i) {
        const auto &channel = tables_[i].channel;
        if (mixture_elastic(tables_[i].kind)) {
            mixtures_[entrance_key(channel.projectile,{channel.target.atomicNumber,0,0.})].push_back(i);
            continue;
        }
        channels_[channel_key(channel)].push_back(i);
        if (!channel.elastic())
            entrances_[entrance_key(channel.projectile, channel.target)].push_back(i);
    }
}

R33CrossSection::EntranceKey R33CrossSection::entrance_key(Ion projectile, Ion target) {
    return {projectile.atomicNumber, projectile.massNumber, target.atomicNumber, target.massNumber};
}

R33CrossSection::ChannelKey R33CrossSection::channel_key(const ReactionChannel &channel) {
    return {entrance_key(channel.projectile, channel.target),
            entrance_key(channel.first, channel.second), channel.qKeV};
}

double R33CrossSection::mb_per_sr(const CrossSectionQuery &query) const {
    return mean_mb_per_sr(query, query.energyKeV, query.energyKeV);
}

double R33CrossSection::mean_mb_per_sr(const CrossSectionQuery &query, double lo, double hi) const {
    return evaluate(query, lo, hi, nullptr);
}

double R33CrossSection::ordered_mb_per_sr(const CrossSectionQuery &query, double lo, double hi,
                                        CrossSectionCursor &cursor) const {
    return evaluate(query, lo, hi, &cursor);
}

double R33CrossSection::weighting_value(const CrossSectionQuery &query) const {
    return evaluate(query, query.energyKeV, query.energyKeV, nullptr, true);
}

R33CrossSection::WeightingRegion R33CrossSection::weighting_region(const CrossSectionQuery &query) const {
    bool explicitRutherford = false, coveredRutherford = false;
    const auto channel = channels_.find(channel_key(query.channel));
    if (channel != channels_.end())
        for (const auto i : channel->second) {
            const auto &entry = tables_[i];
            if (!entry.matches(query.channel, query.detected, query.labCosine))
                continue;
            if (query.energyKeV >= entry.minimumKeV && query.energyKeV <= entry.maximumKeV) {
                if (entry.table)
                    return {&*entry.table};
                coveredRutherford = true;
            }
            explicitRutherford |= !entry.table;
        }
    if (!query.channel.elastic())
        return {};
    const auto mixture = mixtures_.find(entrance_key(query.channel.projectile, {query.channel.target.atomicNumber, 0, 0.}));
    if (mixture != mixtures_.end())
        for (const auto i : mixture->second) {
            const auto &entry = tables_[i];
            if (entry.matches(query.channel, query.detected, query.labCosine) &&
                query.energyKeV >= entry.minimumKeV && query.energyKeV <= entry.maximumKeV)
                return {&*entry.table, true, false, entry.mixtureRutherfordAtOne};
        }
    return {nullptr, false, coveredRutherford || !explicitRutherford};
}

double R33CrossSection::evaluate(const CrossSectionQuery &query, double lo, double hi,
                                CrossSectionCursor *cursor, bool weighting) const {
    const auto region = weighting_region(query);
    if (!region.table) {
        if (!region.rutherford)
            return 0.;
        return weighting ? RutherfordCrossSection{}.weighting_value(query)
                         : RutherfordCrossSection{}.mean_mb_per_sr(query, lo, hi);
    }
    if (!region.mixture)
        return cursor ? region.table->ordered_mb_per_sr(query, lo, hi, *cursor)
                      : region.table->mean_mb_per_sr(query, lo, hi);
    const auto value = cursor ? region.table->ordered_tabulated_value(query.energyKeV, *cursor)
                              : region.table->tabulated_value(query.energyKeV);
    auto normalization = query;
    normalization.screening = RutherfordScreening::none;
    const auto isotopeYield = RutherfordCrossSection{}.mb_per_sr(normalization);
    if (region.table->units() == CrossSectionUnits::rutherford_ratio)
        return isotopeYield * value;
    return value * (isotopeYield * query.energyKeV * query.energyKeV / region.mixtureRutherfordAtOne);
}

void R33CrossSection::append_reactions(Ion projectile, Ion target, DetectedProduct detected,
                                      double cosine, std::vector<ReactionChannel> &channels) const {
    const auto entrance = entrances_.find(entrance_key(projectile, target));
    if (entrance == entrances_.end())
        return;
    for (const auto i : entrance->second) {
        const auto &entry = tables_[i];
        if (entry.channel.projectile == projectile && entry.channel.target == target &&
            entry.matches(entry.channel, detected, cosine) &&
            std::find(channels.begin(), channels.end(), entry.channel) == channels.end())
            channels.push_back(entry.channel);
    }
}

bool R33CrossSection::has_reaction_coverage(Ion projectile,Ion target,DetectedProduct detected,
                                             double cosine,double lower,double upper) const {
    const auto entrance=entrances_.find(entrance_key(projectile,target));
    if (entrance==entrances_.end())
        return false;
    return std::any_of(entrance->second.begin(),entrance->second.end(),[&](auto index) {
        const auto &entry=tables_[index];
        const auto first=std::max(lower,entry.minimumKeV), last=std::min(upper,entry.maximumKeV);
        if (!entry.matches(entry.channel,detected,cosine) || first>=last)
            return false;
        return two_body(entry.channel,detected,std::nextafter(first,last),cosine).size ||
            two_body(entry.channel,detected,std::nextafter(last,first),cosine).size;
    });
}

void R33CrossSection::append_diagnostics(Ion projectile,const ibeamcore::Species &species,
    DetectedProduct detected,double cosine,double lower,double upper,std::vector<CrossSectionDiagnostic> &out) const {
    if (detected!=DetectedProduct::first)
        return;
    const auto z=ibeamcore::atomic_number(species.element);
    const auto naturalAbundances=ibeamcore::natural_isotopes(species.element);
    const bool enrichedSample=!species.isotopes.empty() &&
        !ibeamcore::same_isotopes(species.isotopes,naturalAbundances);
    for (const auto &entry:tables_) {
        if (!entry.table || entry.channel.projectile!=projectile || entry.channel.target.atomicNumber!=z ||
            !entry.matches(entry.channel,detected,cosine) ||
            std::max(lower,entry.minimumKeV)>=std::min(upper,entry.maximumKeV))
            continue;
        if (!mixture_elastic(entry.kind)) {
            const auto isotopes=ibeamcore::resolved_isotopes(species);
            if (std::none_of(isotopes.begin(),isotopes.end(),[&](const auto &isotope) {
                return isotope.massNumber==entry.channel.target.massNumber && isotope.fraction>0.;
            }))
                continue;
        }
        const auto description=entry.description();
        if (entry.kind==R33DataKind::total)
            out.push_back({DiagnosticSeverity::warning,"r33.isotropic_cm",
                "Assuming an isotropic center-of-mass angular distribution for "+description});
        else if (std::abs(std::cos(entry.sourceAngle*std::numbers::pi/180.)-cosine)>cosineTolerance)
            out.push_back({DiagnosticSeverity::warning,"r33.angle_reuse",
                "Reusing "+std::to_string(entry.sourceAngle)+"° data at the detector angle without angular interpolation for "+description});
        if (entry.kind==R33DataKind::estimated_enriched_elastic)
            out.push_back({DiagnosticSeverity::warning,"r33.estimated_enriched_composition",
                std::string("Using an estimated enriched-target composition for ")+
                std::to_string(entry.enrichedMassNumber)+
                entry.naturalElement+": 99% of that isotope, with the remaining 1% distributed in natural-isotope ratios. "+
                "Isotope-resolved elastic yields are inferred from a common Rutherford correction for "+description});
        else if (entry.kind==R33DataKind::natural_elastic && enrichedSample)
            out.push_back({DiagnosticSeverity::warning,"r33.natural_target",
                std::string("Using natural-target data for an enriched composition. Isotope-resolved elastic yields are inferred ")+
                "from a common Rutherford correction for "+description});
    }
}

void R33CrossSection::append_energy_boundaries(const ReactionChannel &channel,
                                               DetectedProduct detected, double cosine,
                                               std::vector<double> &boundaries) const {
    const auto entries = channels_.find(channel_key(channel));
    auto append=[&](const auto &index, const auto &key) {
      if (const auto found=index.find(key);found!=index.end())
      for (const auto i : found->second) {
        const auto &entry = tables_[i];
        if (entry.matches(channel, detected, cosine)) {
            boundaries.push_back(entry.minimumKeV);
            boundaries.push_back(entry.maximumKeV);
        }
      }
    };
    append(channels_,channel_key(channel));
    if (channel.elastic())
        append(mixtures_,entrance_key(channel.projectile,{channel.target.atomicNumber,0,0.}));
}

const LabCrossSectionTable *R33CrossSection::linear_ordinate_table(const CrossSectionQuery &q) const {
    const auto channel = channels_.find(channel_key(q.channel));
    if (channel != channels_.end())
        for (const auto index : channel->second) {
            const auto &entry = tables_[index];
            if (entry.table && entry.matches(q.channel, q.detected, q.labCosine) &&
                q.energyKeV >= entry.minimumKeV && q.energyKeV <= entry.maximumKeV)
                return entry.table->linear_ordinate_table(q);
        }
    return nullptr;
}

void R33CrossSection::append_weighting_knots(const ReactionChannel &channel, DetectedProduct detected,
                                            double cosine, std::vector<double> &knots) const {
    append_energy_boundaries(channel, detected, cosine, knots);
    const auto append = [&](const auto &index, const auto &key) {
        if (const auto found = index.find(key); found != index.end())
            for (const auto i : found->second) {
                const auto &entry = tables_[i];
                if (entry.table && entry.matches(channel, detected, cosine))
                    entry.table->append_knots(entry.minimumKeV, entry.maximumKeV, knots);
            }
    };
    append(channels_, channel_key(channel));
    if (channel.elastic())
        append(mixtures_, entrance_key(channel.projectile, {channel.target.atomicNumber, 0, 0.}));
}

void R33CrossSection::append_step_intervals(const ReactionChannel &channel,
                                            DetectedProduct detected, double cosine,
                                            std::vector<CrossSectionStepInterval> &intervals) const {
    auto append=[&](const auto &index,const auto &key) {
      if (const auto entries=index.find(key);entries!=index.end())
      for (const auto i : entries->second) {
        const auto &entry = tables_[i];
        if (!entry.table || !entry.matches(channel, detected, cosine))
            continue;
        // The brick yield already integrates these differential tables across
        // every knot. Let the detector-resolution criterion control the spatial
        // sampling, while the schedule boundaries still split the transport.
        if (entry.kind == R33DataKind::differential && entry.units == CrossSectionUnits::mb_per_sr)
            continue;
        const auto first = intervals.size();
        entry.table->append_step_intervals(entry.channel, detected, cosine, intervals);
        auto begin = intervals.begin() + first;
        for (auto it = begin; it != intervals.end(); ++it) {
            it->minimumKeV = std::max(it->minimumKeV, entry.minimumKeV);
            it->maximumKeV = std::min(it->maximumKeV, entry.maximumKeV);
        }
        intervals.erase(std::remove_if(begin, intervals.end(), [](const auto &interval) {
            return interval.minimumKeV >= interval.maximumKeV;
        }), intervals.end());
      }
    };
    append(channels_,channel_key(channel));
    if (channel.elastic())
        append(mixtures_,entrance_key(channel.projectile,{channel.target.atomicNumber,0,0.}));
}

std::string R33CrossSection::provenance() const {
    std::string result = "r33;rutherford-fallback";
    for (const auto &entry : tables_) {
        result += ";" + (entry.table ? entry.table->provenance() : std::string("default_rbs"));
        if (entry.kind==R33DataKind::total)
            result += ":isotropic-cm";
        else if (entry.kind==R33DataKind::natural_elastic)
            result += ":natural-rutherford-correction";
        else if (entry.kind==R33DataKind::estimated_enriched_elastic)
            result += ":estimated-enriched-rutherford-correction";
        if (entry.kind!=R33DataKind::total && entry.table &&
            std::abs(std::cos(entry.sourceAngle*std::numbers::pi/180.)-entry.cosine)>cosineTolerance)
            result += ":reused-"+std::to_string(entry.sourceAngle)+"deg";
        result += "[" + std::to_string(entry.minimumKeV) + "," +
                  std::to_string(entry.maximumKeV) + "]keV";
    }
    return result;
}
}
