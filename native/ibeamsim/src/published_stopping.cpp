#include "physics_data.h"
#include <ibeamsim/stopping_power.h>
#include <ibeamcore/isotopes.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <locale>
#include <map>
#include <sstream>
#include <stdexcept>
#include <tuple>

namespace ibeamsim {
namespace {
constexpr int elements=92;
using Coefficients=std::array<double,12>;
using CoefficientTable=std::array<Coefficients,elements+1>;

std::ifstream openData(const std::filesystem::path &path) {
    std::ifstream input(path);
    if (!input)
        throw std::runtime_error("Missing stopping data: "+path.string());
    input.imbue(std::locale::classic());
    return input;
}

void readCoefficients(std::ifstream &input,CoefficientTable &table,int headers,int skip,
                      int offset,int count,bool indexed) {
    std::string line;
    for (int i=0;i<headers;++i)
        std::getline(input,line);
    for (int z=1;z<=elements;++z) {
        if (!std::getline(input,line))
            throw std::runtime_error("Incomplete electronic stopping coefficient table");
        std::istringstream row(line);
        row.imbue(std::locale::classic());
        std::string token;
        for (int col=0;col<skip;++col)
            row >> token;
        if (indexed && std::stoi(token)!=z)
            throw std::runtime_error("Electronic stopping coefficient table is out of atomic-number order");
        for (int i=offset;i<offset+count;++i)
            if (!(row>>table[z][i]) || !std::isfinite(table[z][i]))
                throw std::runtime_error("Invalid electronic stopping coefficient");
    }
}

double harmonic(double low,double high) {
    return low*high/(low+high);
}

double zieglerHydrogen(const Coefficients &c,int z,double e) {
    if (e>=10000.) {
        const double x=std::log(e)/e;
        return c[8]+x*(c[9]+x*c[10])+c[11]/x;
    }
    const double fit=std::max(e,10.);
    const auto low=c[0]*std::pow(fit,c[1])+c[2]*std::pow(fit,c[3]);
    const auto high=c[4]/std::pow(fit,c[5])*std::log(c[6]/fit+c[7]*fit);
    const auto s=harmonic(low,high);
    return e<10. ? s*std::pow(e/10.,z>6 ? .45 : .35) : s;
}

double andersenHydrogen(const Coefficients &c,double e) {
    if (e>=1000.) {
        const double gamma=1.+e/931494.10242;
        const double betaSquared=1.-1./(gamma*gamma);
        const double x=std::log(e);
        const double correction=c[7]+x*(c[8]+x*(c[9]+x*(c[10]+x*c[11])));
        return c[5]/betaSquared*(std::log(c[6]*betaSquared/(1.-betaSquared))-betaSquared-correction);
    }
    const auto fit=std::max(10.,e);
    const auto s=harmonic(c[1]*std::pow(fit,.45),c[2]/fit*std::log1p(c[3]/fit+c[4]*fit));
    return e<10. ? s*std::pow(e/10.,.45) : s;
}

double zieglerHelium(const Coefficients &c,int z,double e) {
    const auto x=std::log(std::max(e,1.));
    const auto polynomial=.2865+x*(.1266+x*(-.001429+x*(.02402+x*(-.01135+x*.001475))));
    const auto shift=7.6-x;
    const auto correction=1.+(.007+.00005*z)*std::exp(-shift*shift);
    const auto value=4.*(-std::expm1(-std::clamp(polynomial,0.,30.)))*correction*correction*
        zieglerHydrogen(c,z,std::max(e,1.));
    return e<1. ? value*std::sqrt(e) : value;
}

double andersenHelium(const Coefficients &c,double e) {
    const auto fit=std::max(e,1.);
    const auto s=harmonic(c[0]*std::pow(fit,c[1]),c[2]/fit*std::log1p(c[3]/fit+c[4]*fit));
    return e<1. ? s*std::sqrt(e) : s;
}

struct NuclearTerm {
    double reducedEnergyPerKeV;
    double scale;
};

struct StoppingMixture {
    Ion projectile{};
    std::vector<ibeamcore::Species> composition;
    std::vector<std::pair<int,double>> electronic;
    std::vector<NuclearTerm> nuclear;
};

const StoppingMixture &stoppingMixture(Ion projectile,const ibeamcore::Layer &material) {
    // Transport interleaves the incident ion and ejectiles. Cache only the
    // energy-independent factors of recent materials on this worker.
    thread_local std::array<StoppingMixture,4> mixtures;
    thread_local std::size_t next=0;
    const auto found=std::find_if(mixtures.begin(),mixtures.end(),[&](const auto &mix) {
        return mix.projectile==projectile && mix.composition==material.species;
    });
    if (found!=mixtures.end())
        return *found;

    StoppingMixture mix;
    mix.projectile=projectile;
    mix.composition=material.species;
    const auto z1=projectile.atomicNumber;
    for (const auto &species:material.species) {
        if (species.concentration<=0.)
            continue;
        const auto z=ibeamcore::atomic_number(species.element);
        if (z<1 || z>elements)
            throw std::out_of_range("No light-ion stopping coefficients for "+species.element);
        mix.electronic.emplace_back(z,species.concentration);
        const double screening=std::pow(z1,.23)+std::pow(z,.23);
        for (const auto &isotope:ibeamcore::resolved_isotopes(species)) {
            if (isotope.fraction<=0.)
                continue;
            const auto mass=ion(species.element,isotope.massNumber).massU;
            const double massSum=projectile.massU+mass;
            mix.nuclear.push_back({32.53*mass/(massSum*z1*z*screening),
                species.concentration*isotope.fraction*.008462*z1*z*projectile.massU/(massSum*screening)});
        }
    }
    auto &slot=mixtures[next];
    slot=std::move(mix);
    next=(next+1)%mixtures.size();
    return slot;
}

class LightIonStopping final : public StoppingPowerProvider {
public:
    explicit LightIonStopping(PublishedStoppingModel model) : model_(model) {
        const auto directory=detail::internal_stopping_directory();
        if (model==PublishedStoppingModel::andersen_ziegler) {
            auto h=openData(directory/"STOPH.DAT"), he=openData(directory/"STOPHE.DAT");
            readCoefficients(h,hydrogen_,0,2,0,12,true);
            readCoefficients(he,helium_,0,2,0,5,true);
        } else {
            auto low=openData(directory/"SCOEF.95A"), high=openData(directory/"SCOEF.95B");
            readCoefficients(low,hydrogen_,2,8,0,8,false);
            readCoefficients(high,hydrogen_,2,0,8,4,false);
        }
        if (model==PublishedStoppingModel::zb_kkk)
            for (const auto name:{"1H","2H","3H","3He","4He"})
                for (const auto symbol:{"C","Si"}) {
                    const auto projectile=ion(name);
                    const int target=ibeamcore::atomic_number(symbol);
                    const auto file=directory/("KKKNS_"+std::to_string(projectile.atomicNumber)+"_"+
                        std::to_string(projectile.massNumber)+"_"+std::to_string(target)+".dat");
                    if (!std::filesystem::is_regular_file(file))
                        continue;
                    auto input=openData(file);
                    double e=0.,se=0.,sn=0.;
                    std::vector<std::pair<double,double>> table;
                    while (input>>e>>se>>sn) {
                        if ((!table.empty() && e<=table.back().first) || e<=0. || !std::isfinite(e) ||
                            se<0. || !std::isfinite(se))
                            throw std::invalid_argument("Invalid KKK stopping table: "+file.string());
                        table.emplace_back(e,se);
                    }
                    if (!input.eof() || table.size()<2)
                        throw std::invalid_argument("Invalid KKK stopping table: "+file.string());
                    kkk_.emplace(std::tuple{projectile.atomicNumber,projectile.massNumber,target},std::move(table));
                }
    }

    StoppingPower evaluate(Ion projectile,const ibeamcore::Layer &material,double energy) const override {
        const auto z1=projectile.atomicNumber;
        const auto e=energy/projectile.massU;
        if (z1<1 || z1>2)
            throw std::out_of_range(provenance()+" is implemented for hydrogen and helium isotopes");
        if (!(e>=0. && e<=100000.) || (model_==PublishedStoppingModel::andersen_ziegler && z1==2 && 4.*e>=10000.))
            throw std::out_of_range("Energy is outside the "+provenance()+" fit for this ion");
        if (e==0.)
            return {};
        const auto &mix=stoppingMixture(projectile,material);
        StoppingPower result;
        for (const auto &[z,fraction]:mix.electronic) {
            const auto kkk=kkk_.find({z1,projectile.massNumber,z});
            double se=0.;
            if (kkk!=kkk_.end() && e>=10. && energy>=kkk->second.front().first && energy<=kkk->second.back().first) {
                const auto &table=kkk->second;
                const auto high=std::lower_bound(table.begin(),table.end(),energy,
                    [](const auto &point,double value) {return point.first<value;});
                if (high==table.begin())
                    se=high->second;
                else {
                    const auto low=std::prev(high);
                    se=std::lerp(low->second,high->second,(energy-low->first)/(high->first-low->first));
                }
            } else {
                const auto ev=model_==PublishedStoppingModel::andersen_ziegler
                    ? z1==1 ? andersenHydrogen(hydrogen_[z],e) : andersenHelium(helium_[z],4.*e)
                    : z1==1 ? zieglerHydrogen(hydrogen_[z],z,e) : zieglerHelium(hydrogen_[z],z,e);
                se=ev/1000.;
            }
            if (!std::isfinite(se) || se<0.)
                throw std::domain_error("Invalid "+provenance()+" electronic stopping for atomic number "+std::to_string(z));
            result.electronic+=fraction*se;
        }
        for (const auto &[reducedEnergyPerKeV,scale]:mix.nuclear) {
            const double reduced=reducedEnergyPerKeV*energy;
            const double factor=reduced<=30. ? std::log1p(1.1383*reduced)/
                (2.*(reduced+.01321*std::pow(reduced,.21226)+.19593*std::sqrt(reduced))) :
                std::log(reduced)/(2.*reduced);
            result.nuclear+=scale*factor;
        }
        return result;
    }

    std::string provenance() const override {
        switch (model_) {
        case PublishedStoppingModel::andersen_ziegler: return "Andersen/Ziegler";
        case PublishedStoppingModel::ziegler_biersack: return "Ziegler/Biersack";
        case PublishedStoppingModel::zb_kkk: return "ZB+KKK";
        }
        throw std::invalid_argument("Unknown electronic stopping model");
    }

private:
    PublishedStoppingModel model_;
    CoefficientTable hydrogen_{},helium_{};
    std::map<std::tuple<int,int,int>,std::vector<std::pair<double,double>>> kkk_;
};
}

std::shared_ptr<const StoppingPowerProvider> published_stopping_power(PublishedStoppingModel model) {
    switch (model) {
    case PublishedStoppingModel::andersen_ziegler: {
        static auto provider=std::make_shared<LightIonStopping>(model);
        return provider;
    }
    case PublishedStoppingModel::ziegler_biersack: {
        static auto provider=std::make_shared<LightIonStopping>(model);
        return provider;
    }
    case PublishedStoppingModel::zb_kkk: {
        static auto provider=std::make_shared<LightIonStopping>(model);
        return provider;
    }
    }
    throw std::invalid_argument("Unknown electronic stopping model");
}
}
