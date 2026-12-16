#include <ibeamfit/fit.h>
#include <ibeamcore/io/reader.h>
#include <ibeamai/inference/options.h>
#include <ibeamcore/parameter.h>
#include <ibeamai/model/metadata.h>
#include <ibeamcore/processing/rebin.h>
#include <ibeamsim/engine.h>
int main() {
    (void)ibeamfit::arrde_available();
    ibeamcore::io::ReadOptions reader_options;
    if (reader_options.channel_base != 0) return 1;
    ibeamai::model::SpectraSchema spectra{{{"RBS", 4}, {"NRA", 3}}};
    if (spectra.width() != 7 || spectra.offset("NRA") != 4)
        return 1;
    ibeamsim::IBeamEngine simulator({});
    if (simulator.provenance().empty())
        return 1;
    ibeamcore::Counts counts{2, 4}, edges{0, 1, 2};
    auto result = ibeamcore::processing::rebin(counts, edges, edges);
    return result == counts ? 0 : 1;
}
