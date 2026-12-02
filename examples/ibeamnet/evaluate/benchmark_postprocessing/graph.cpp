// Isolated ONNX execution using the same Session implementation as native inference.
#include "session.h"
#include <ibeamlab/inference/models.h>
#include <windows.h>
#include <chrono>
#include <fstream>
#include <iostream>
#include <iomanip>
int main(int argc,char **argv) {
    try {
        if(argc!=4)throw std::runtime_error("usage: graph_benchmark package samples.bin output_directory");
        SetDefaultDllDirectories(LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
        if(const char *dirs=std::getenv("IBEAMLAB_BENCHMARK_DLL_DIRS")) {
            std::string paths(dirs);std::size_t pos=0;
            while(pos<paths.size()) {auto end=paths.find(';',pos);
                auto path=std::filesystem::path(paths.substr(pos,end==std::string::npos?end:end-pos));
                if(!AddDllDirectory(path.wstring().c_str()))throw std::runtime_error("DLL directory failed");
                if(end==std::string::npos)break;pos=end+1;
            }
        }
        GROUP_AFFINITY affinity{};affinity.Mask=static_cast<KAFFINITY>(1)<<8;
        if(!SetThreadGroupAffinity(GetCurrentThread(),&affinity,nullptr))throw std::runtime_error("Affinity failed");
        auto p=ibeamlab::model::Package::open(argv[1]);
        const std::filesystem::path out=argv[3];
        std::ofstream graph(out/"model.onnx",std::ios::binary);graph.write(reinterpret_cast<const char*>(p.graph.data()),p.graph.size());graph.close();
        std::ifstream in(argv[2],std::ios::binary);std::uint64_t n,l,e;
        in.read(reinterpret_cast<char*>(&n),8);in.read(reinterpret_cast<char*>(&l),8);in.read(reinterpret_cast<char*>(&e),8);
        if(n!=256 || l!=8 || e!=13)throw std::runtime_error("Unexpected samples");
        std::vector<double> t(n*l),c(n*l*e);in.read(reinterpret_cast<char*>(t.data()),t.size()*8);in.read(reinterpret_cast<char*>(c.data()),c.size()*8);
        if(!in)throw std::runtime_error("Read failed");
        constexpr int batch=128;std::vector<float> x(batch*l*e),y(batch*p.metadata.output_width());
        for(int b=0;b<batch;++b)for(std::size_t j=0;j<l;++j)for(std::size_t k=0;k<e;++k)x[(b*l+j)*e+k]=static_cast<float>(t[b*l+j]*c[(b*l+j)*e+k]*.0001);
        std::ofstream csv(out/"graph.csv");csv<<std::setprecision(12)<<"provider,threads,repetition,iterations,elapsed_seconds,spectra_per_second\n";
        using Clock=std::chrono::steady_clock;
        const auto &metadata=std::get<ibeamlab::model::ForwardModelMetadata>(p.metadata.model);
        const auto &schema=std::get<ibeamlab::model::LayerInputSchema>(metadata.input_preparation);
        std::vector<ibeamlab::core::Experiment> experiments(batch);
        for(int b=0;b<batch;++b) {
            auto &input=experiments[b];input.setup=metadata.reference_setup;
            auto &a=input.setup.measurements.at(0).acquisition;
            a.particlesSr=1e12;a.realTime=160.2176634;a.liveTime=.8*a.realTime;
            input.sample.layers.resize(l);
            for(std::size_t j=0;j<l;++j) {auto &layer=input.sample.layers[j];layer.thickness=t[b*l+j];
                for(std::size_t k=0;k<e;++k)layer.species.push_back({schema.elements[k],c[(b*l+j)*e+k],{}});
            }
        }
        for(bool gpu:{false,true}) {
            ibeamlab::inference::InferenceOptions opt;opt.execution_provider=gpu?ibeamlab::inference::ExecutionProvider::Cuda:ibeamlab::inference::ExecutionProvider::Cpu;
            opt.intra_op_threads=gpu?1:4;opt.inter_op_threads=1;opt.allow_tf32=false;
            ibeamlab::inference::detail::Session session(p,opt);
            auto run=[&]{session.run(x,y,batch,l);};
            for(int i=0;i<15;++i)run();
            for(int r=0;r<7;++r) {
                auto start=Clock::now();run();double probe=std::chrono::duration<double>(Clock::now()-start).count();
                int iterations=std::max(1,static_cast<int>(.5/probe));start=Clock::now();
                for(int i=0;i<iterations;++i)run();
                double seconds=std::chrono::duration<double>(Clock::now()-start).count();
                csv<<(gpu?"cuda":"cpu")<<','<<opt.intra_op_threads<<','<<r<<','<<iterations<<','<<seconds<<','<<batch*iterations/seconds<<'\n';csv.flush();
            }
            std::cout<<(gpu?"GPU":"CPU")<<" graph complete\n";
        }
        // Separate single-instance complete-prediction measurements, no other resident sessions.
        for(bool gpu:{false,true}) {
            ibeamlab::inference::InferenceOptions opt;opt.execution_provider=gpu?ibeamlab::inference::ExecutionProvider::Cuda:ibeamlab::inference::ExecutionProvider::Cpu;
            opt.intra_op_threads=gpu?1:4;opt.inter_op_threads=1;opt.allow_tf32=false;
            ibeamlab::inference::ForwardModel model(p,opt);std::vector<ibeamlab::simulation::Result> results(batch);
            auto run=[&]{model.predict_batch(experiments,results);};
            for(int i=0;i<15;++i)run();
            for(int r=0;r<7;++r) {auto start=Clock::now();run();double probe=std::chrono::duration<double>(Clock::now()-start).count();
                int iterations=std::max(1,static_cast<int>(.5/probe));start=Clock::now();
                for(int i=0;i<iterations;++i)run();
                double seconds=std::chrono::duration<double>(Clock::now()-start).count();
                csv<<(gpu?"cuda_full":"cpu_full")<<','<<opt.intra_op_threads<<','<<r<<','<<iterations<<','<<seconds<<','<<batch*iterations/seconds<<'\n';csv.flush();
            }
        }
        return 0;
    }catch(const std::exception &e){std::cerr<<e.what()<<'\n';return 1;}
}
