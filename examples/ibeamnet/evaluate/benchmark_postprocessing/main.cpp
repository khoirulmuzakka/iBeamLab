// Native sequential microbenchmark of the kernels used by ForwardModel::Impl::finish_spectrum.
// No ONNX execution, Python loop, file I/O or allocation of new workspaces is timed.
#include <ibeamai/model/package.h>
#include <ibeamai/processing/transforms.h>
#include <ibeamcore/processing/rebin.h>
#include <ibeamcore/processing/pileup.h>
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <windows.h>

using Clock=std::chrono::steady_clock;
volatile double observed=0;

struct Processor {
    ibeamcore::Measurement reference,actual;
    ibeamai::processing::TransformPlan transform;
    ibeamcore::processing::PileupWorkspace workspace;
    ibeamcore::Counts counts,scratch,old_edges,new_edges,output,bare,rebinned,scaled,piled;
    std::size_t width,destination;
    double tau;
    Processor(const ibeamai::model::ForwardModelMetadata &f,std::size_t n,std::size_t dest,
              double gain,double offset,double exposure,double resolving)
      :reference(f.reference_setup.measurements.at(0)),actual(reference),
       transform(f.output_transform.at(0).transform,n),width(n),destination(dest),tau(resolving) {
        actual.detector.calibrationLinear=gain;actual.detector.calibrationOffset=offset;
        actual.acquisition={exposure,exposure*1.602176634e-19/(200e-9*.005),0};
        actual.acquisition.liveTime=.8*actual.acquisition.realTime;
        old_edges.resize(width+1);new_edges.resize(dest+1);output.resize(2*dest-1);
        rebinned.resize(dest);piled.resize(2*dest-1);
    }
    void full(std::span<const float> values) {
        counts.assign(values.begin(),values.end());
        transform.apply(std::span<double>(counts));
        ibeamcore::validate_counts(counts);
        ibeamcore::channel_edges(reference.detector,old_edges);
        ibeamcore::channel_edges(actual.detector,new_edges);
        scratch.resize(destination);
        ibeamcore::processing::rebin(counts,old_edges,new_edges,scratch,ibeamcore::processing::Coverage::ZeroOutside);
        counts.swap(scratch);ibeamcore::validate_counts(counts);
        const double factor=actual.acquisition.particlesSr/reference.acquisition.particlesSr;
        for(auto &v:counts)v*=factor;
        ibeamcore::validate_counts(counts);
        scratch.resize(2*counts.size()-1);
        ibeamcore::processing::apply_pileup(counts,scratch,actual.acquisition.realTime,actual.acquisition.liveTime,tau,workspace);
        counts.swap(scratch);ibeamcore::validate_counts(counts);
        std::copy(counts.begin(),counts.end(),output.begin());
    }
    void prepare_isolated(std::span<const float> values) {
        bare.assign(values.begin(),values.end());transform.apply(std::span<double>(bare));
        rebin_only();scaled=rebinned;
        for(auto &v:scaled)v*=actual.acquisition.particlesSr/reference.acquisition.particlesSr;
        pileup_only();
    }
    void rebin_only() {
        ibeamcore::channel_edges(reference.detector,old_edges);ibeamcore::channel_edges(actual.detector,new_edges);
        ibeamcore::processing::rebin(bare,old_edges,new_edges,rebinned,ibeamcore::processing::Coverage::ZeroOutside);
        ibeamcore::validate_counts(rebinned);
    }
    void pileup_only() {
        ibeamcore::processing::apply_pileup(scaled,piled,actual.acquisition.realTime,actual.acquisition.liveTime,tau,workspace);
        ibeamcore::validate_counts(piled);
    }
};

int main(int argc,char **argv) {
    try {
        if(argc!=4)throw std::runtime_error("usage: postprocessing_benchmark package input.bin output_directory");
        GROUP_AFFINITY affinity{};affinity.Group=0;affinity.Mask=static_cast<KAFFINITY>(1)<<8;
        const bool pinned=SetThreadGroupAffinity(GetCurrentThread(),&affinity,nullptr)!=0;
        auto package=ibeamai::model::Package::open(argv[1]);
        const auto &f=std::get<ibeamai::model::ForwardModelMetadata>(package.metadata.model);
        if(f.output_spectra.spectra.size()!=1)throw std::runtime_error("Expected one spectrum");
        const auto &steps=f.output_preparation.at(0).steps;
        if(steps.size()!=3 || !std::holds_alternative<ibeamai::model::Rebin>(steps[0]) ||
           !std::holds_alternative<ibeamai::model::ExposureScale>(steps[1]) || !std::holds_alternative<ibeamai::model::Pileup>(steps[2]))
            throw std::runtime_error("Expected Rebin -> ExposureScale -> Pileup");
        const auto rebin=std::get<ibeamai::model::Rebin>(steps[0]);
        const auto pileup=std::get<ibeamai::model::Pileup>(steps[2]);
        std::ifstream input(argv[2],std::ios::binary);std::uint64_t samples=0,width=0;
        input.read(reinterpret_cast<char*>(&samples),8);input.read(reinterpret_cast<char*>(&width),8);
        if(samples==0 || width!=f.output_spectra.spectra[0].channels)throw std::runtime_error("Input shape mismatch");
        std::vector<float> data(samples*width);input.read(reinterpret_cast<char*>(data.data()),data.size()*sizeof(float));
        if(!input)throw std::runtime_error("Input read failed");
        const std::filesystem::path outdir=argv[3];
        std::ofstream csv(outdir/"timings.csv");csv<<std::setprecision(12);
        csv<<"grid,setting,input_channels,rebin_channels,output_channels,stage,repetition,iterations,elapsed_seconds,seconds_per_spectrum,spectra_per_second\n";
        constexpr int warmup=128,repetitions=7,iterations=512;
        struct Setting{const char *name;double gain,offset,exposure;};
        const Setting settings[]={{"reference",2.63714,0,1e12},{"setting_1",3.,-20.,1e10},{"setting_4",1.5,20.,1e13}};
        for(auto grid:{std::string("packaged"),std::string("expanded")}) {
            if(std::getenv("IBEAMLAB_POSTPROCESS_REFERENCE_ONLY") && grid!="packaged")continue;
            const auto destination=grid=="packaged"?(rebin.channels?rebin.channels:width):8193;
            for(const auto &setting:settings) {
                if(std::getenv("IBEAMLAB_POSTPROCESS_REFERENCE_ONLY") && std::string(setting.name)!="reference")continue;
                Processor p(f,width,destination,setting.gain,setting.offset,setting.exposure,pileup.tau_seconds);
                auto row=[&](int i){return std::span<const float>(data).subspan((i%samples)*width,width);};
                for(int i=0;i<warmup;++i)p.full(row(i));
                p.prepare_isolated(row(0));
                if(grid=="packaged" && std::string(setting.name)=="setting_4") {
                    p.full(row(0));std::ofstream verify(outdir/"verification_output.bin",std::ios::binary);
                    verify.write(reinterpret_cast<const char*>(p.output.data()),p.output.size()*sizeof(double));
                }
                for(const auto stage:{std::string("full_postprocessing"),std::string("rebin_only"),std::string("pileup_only")}) {
                    std::vector<double> timings;
                    for(int repeat=0;repeat<repetitions;++repeat) {
                        auto start=Clock::now();
                        for(int i=0;i<iterations;++i) {
                            if(stage=="full_postprocessing")p.full(row(i));
                            else if(stage=="rebin_only")p.rebin_only();
                            else p.pileup_only();
                        }
                        const double elapsed=std::chrono::duration<double>(Clock::now()-start).count();
                        // Consume results outside the timed block; library calls use observable output buffers.
                        observed=observed+(stage=="full_postprocessing"?p.output[100]:stage=="rebin_only"?p.rebinned[100]:p.piled[100]);
                        const double seconds=elapsed/iterations;timings.push_back(seconds);
                        csv<<grid<<','<<setting.name<<','<<width<<','<<destination<<','<<2*destination-1<<','<<stage<<','<<repeat<<','<<iterations<<','<<elapsed<<','<<seconds<<','<<1/seconds<<'\n';
                    }
                    std::sort(timings.begin(),timings.end());const double median=timings[timings.size()/2];
                    std::cout<<grid<<' '<<setting.name<<' '<<stage<<": "<<median*1e6<<" us/spectrum; "<<1/median<<" spectra/s\n";
                }
            }
        }
        std::ofstream meta(outdir/"native_metadata.json");
        meta<<"{\"single_thread\":true,\"pinned_group_0_logical_cpu_8\":"<<(pinned?"true":"false")
            <<",\"warmup\":"<<warmup<<",\"repetitions\":"<<repetitions<<",\"iterations_per_repetition\":"<<iterations
            <<",\"input_spectra\":"<<samples<<",\"tau_seconds\":"<<pileup.tau_seconds
            <<",\"msvc_full_version\":"<<_MSC_FULL_VER<<"}\n";
        return 0;
    } catch(const std::exception &error){std::cerr<<error.what()<<'\n';return 1;}
}
