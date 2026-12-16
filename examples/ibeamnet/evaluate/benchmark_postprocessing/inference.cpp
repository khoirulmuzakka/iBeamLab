// Time the actual native ForwardModel::predict_batch path, including postprocessing.
#include <ibeamai/inference/models.h>
#include <simnra/simulator.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <atomic>
#include <barrier>
#include <thread>
#define NOMINMAX
#include <windows.h>

using Clock=std::chrono::steady_clock;
volatile double checksum_value=0;
struct GpuMemory {
    struct Info{unsigned long long total,free,used;};
    HMODULE library=LoadLibraryW(L"nvml.dll");
    void *device=nullptr;
    using Init=int(*)();using Handle=int(*)(unsigned,void**);using Query=int(*)(void*,Info*);
    Query query=nullptr;
    GpuMemory(){if(!library)throw std::runtime_error("NVML unavailable");
        auto init=reinterpret_cast<Init>(GetProcAddress(library,"nvmlInit_v2"));
        auto handle=reinterpret_cast<Handle>(GetProcAddress(library,"nvmlDeviceGetHandleByIndex_v2"));
        query=reinterpret_cast<Query>(GetProcAddress(library,"nvmlDeviceGetMemoryInfo"));
        if(!init || !handle || !query || init()!=0 || handle(0,&device)!=0)throw std::runtime_error("NVML initialization failed");
    }
    Info read(){Info info{};if(query(device,&info)!=0)throw std::runtime_error("NVML memory query failed");return info;}
};

int main(int argc,char **argv) {
    try {
        if(argc!=4)throw std::runtime_error("usage: inference_benchmark package samples.bin output_directory");
        if(const char *directories=std::getenv("IBEAMLAB_BENCHMARK_DLL_DIRS")) {
            SetDefaultDllDirectories(LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
            std::string paths(directories);std::size_t start=0;
            while(start<paths.size()) {
                auto end=paths.find(';',start);
                const auto path=std::filesystem::path(paths.substr(start,end==std::string::npos?end:end-start));
                if(!AddDllDirectory(path.wstring().c_str()))throw std::runtime_error("Cannot add DLL search directory");
                if(end==std::string::npos)break;
                start=end+1;
            }
        }
        GROUP_AFFINITY affinity{};affinity.Group=0;affinity.Mask=static_cast<KAFFINITY>(1)<<8;
        const bool pinned=!std::getenv("IBEAMLAB_BENCHMARK_SIMNRA") && SetThreadGroupAffinity(GetCurrentThread(),&affinity,nullptr)!=0;
        auto package=ibeamai::model::Package::open(argv[1]);
        const auto &f=std::get<ibeamai::model::ForwardModelMetadata>(package.metadata.model);
        const auto &schema=std::get<ibeamai::model::LayerInputSchema>(f.input_preparation);
        std::ifstream in(argv[2],std::ios::binary);
        std::uint64_t n=0,layers=0,elements=0;
        in.read(reinterpret_cast<char*>(&n),8);in.read(reinterpret_cast<char*>(&layers),8);in.read(reinterpret_cast<char*>(&elements),8);
        if(n!=256 || layers!=8 || elements!=schema.elements.size())throw std::runtime_error("Unexpected sample shape");
        std::vector<double> thickness(n*layers),fraction(n*layers*elements);
        in.read(reinterpret_cast<char*>(thickness.data()),thickness.size()*8);
        in.read(reinterpret_cast<char*>(fraction.data()),fraction.size()*8);
        if(!in)throw std::runtime_error("Sample file read failed");
        std::vector<ibeamcore::Experiment> inputs(n);
        auto setup=f.reference_setup;
        auto &m=setup.measurements.at(0);
        m.acquisition.particlesSr=1e12;
        m.acquisition.realTime=1e12*1.602176634e-19/(200e-9*.005);
        m.acquisition.liveTime=.8*m.acquisition.realTime;
        for(std::size_t i=0;i<n;++i) {
            auto &x=inputs[i];x.setup=setup;x.sample.layers.resize(layers);
            for(std::size_t l=0;l<layers;++l) {
                auto &layer=x.sample.layers[l];layer.thickness=thickness[i*layers+l];
                for(std::size_t e=0;e<elements;++e)
                    layer.species.push_back({schema.elements[e],fraction[(i*layers+l)*elements+e],{}});
            }
            x.validate();
        }
        const std::filesystem::path out=argv[3];
        if(const char *reference=std::getenv("IBEAMLAB_BENCHMARK_SIMNRA")) {
            std::ofstream csv(out/"simnra.csv");csv<<std::setprecision(12);
            csv<<"workers,batch,repetition,iterations,elapsed_seconds,spectra_per_second\n";
            std::ofstream meta(out/"simnra_metadata.txt");
            constexpr int batch=128;
            for(int workers:{64,128}) {
                simnra::Config config;
                config.methods.push_back({"RBS",reference,m.beam.particle});
                config.workers=workers;config.fast_calculation=true;config.multithreaded_apartment=true;
                simnra::Simulator simulator(config);
                std::cout<<"SIMNRA workers "<<workers<<" initialized"<<std::endl;
                auto run=[&]{
                    auto results=simulator.simulate_batch(std::span<const ibeamcore::Experiment>(inputs).first(batch));
                    if(results.size()!=batch)throw std::runtime_error("Incomplete SIMNRA batch");
                    for(auto &r:results){if(r.failure)throw std::runtime_error(r.failure->message);
                        if(r.spectra.empty())throw std::runtime_error("No SIMNRA spectrum");
                        double total=0;for(double v:r.spectra.at(0).counts){if(!std::isfinite(v) || v<0)throw std::runtime_error("Invalid SIMNRA spectrum");total+=v;}
                        if(total<=0)throw std::runtime_error("Empty SIMNRA signal");
                        checksum_value=checksum_value+total;
                    }
                };
                for(int w=0;w<3;++w)run();
                meta<<"workers="<<workers<<" "<<simulator.provenance()<<'\n';meta.flush();
                auto start=Clock::now();run();double probe=std::chrono::duration<double>(Clock::now()-start).count();
                const int iterations=std::clamp(static_cast<int>(1./probe),1,16);
                for(int r=0;r<7;++r){start=Clock::now();for(int i=0;i<iterations;++i)run();
                    double seconds=std::chrono::duration<double>(Clock::now()-start).count();
                    csv<<workers<<','<<batch<<','<<r<<','<<iterations<<','<<seconds<<','<<batch*iterations/seconds<<'\n';csv.flush();
                    std::cout<<"SIMNRA workers "<<workers<<" round "<<r+1<<"/7: "<<batch*iterations/seconds<<" spectra/s"<<std::endl;
                }
                simulator.close();
            }
            return 0;
        }
        if(std::getenv("IBEAMLAB_BENCHMARK_HYBRID")) {
            const char *gpu_setting=std::getenv("IBEAMLAB_BENCHMARK_GPUS");
            const int gpus=gpu_setting?std::stoi(gpu_setting):8;
            if(gpus<1 || gpus>128)throw std::runtime_error("Invalid GPU instance count");
            const int workers=gpus+4;
            const char *cpu_threads_setting=std::getenv("IBEAMLAB_BENCHMARK_CPU_THREADS");
            const int cpu_threads=cpu_threads_setting?std::stoi(cpu_threads_setting):1;
            if(cpu_threads<1)throw std::runtime_error("CPU threads must be positive");
            const char *batch_setting=std::getenv("IBEAMLAB_BENCHMARK_BATCH");
            const int selected_batch=batch_setting?std::stoi(batch_setting):0;
            if(selected_batch && (selected_batch<1 || selected_batch>256))throw std::runtime_error("Invalid batch size");
            std::vector<std::unique_ptr<ibeamai::inference::ForwardModel>> models;
            std::vector<std::vector<ibeamcore::simulation::Result>> outputs(workers);
            std::unique_ptr<GpuMemory> memory;
            std::ofstream memory_csv;
            if(std::getenv("IBEAMLAB_BENCHMARK_MEMORY")) {
                memory=std::make_unique<GpuMemory>();memory_csv.open(out/"memory.csv");
                memory_csv<<"gpu_sessions,cpu_sessions,total_bytes,used_bytes,free_bytes\n";
                auto info=memory->read();memory_csv<<0<<','<<0<<','<<info.total<<','<<info.used<<','<<info.free<<std::endl;
            }
            double agreement=0;
            for(int w=0;w<workers;++w) {
                if(memory && w<gpus && memory->read().free<1536ull*1024*1024)throw std::runtime_error("Stopped before exhausting GPU memory: below 1.5 GiB free");
                ibeamai::inference::InferenceOptions options;
                options.execution_provider = w < gpus ? ibeamai::inference::ExecutionProvider::Cuda
                                                      : ibeamai::inference::ExecutionProvider::Cpu;
                options.intra_op_threads=w<gpus?1:cpu_threads;options.inter_op_threads=1;options.allow_tf32=false;
                models.push_back(std::make_unique<ibeamai::inference::ForwardModel>(package,options));
                const auto initial_batch=memory?static_cast<std::size_t>(selected_batch?selected_batch:128):n;
                outputs[w].resize(n);
                for(int warm=0;warm<(memory?5:1);++warm)models[w]->predict_batch(
                    std::span<const ibeamcore::Experiment>(inputs).first(initial_batch),std::span<ibeamcore::simulation::Result>(outputs[w]).first(initial_batch));
                if(memory){auto info=memory->read();memory_csv<<std::min(w+1,gpus)<<','<<std::max(0,w+1-gpus)<<','<<info.total<<','<<info.used<<','<<info.free<<std::endl;}
                if(w)for(std::size_t i=0;i<initial_batch;++i) {
                    double error=0,total=0;
                    for(std::size_t j=0;j<outputs[0][i].spectra[0].counts.size();++j) {
                        const double a=outputs[0][i].spectra[0].counts[j];
                        error+=std::abs(a-outputs[w][i].spectra[0].counts[j]);total+=a;
                    }
                    agreement=std::max(agreement,error/total);
                }
            }
            if(agreement>1e-4)throw std::runtime_error("Hybrid prediction agreement failed");
            struct Task{int gpu,cpu,batch;};
            std::vector<Task> tasks;
            for(int b:{8,16,32,64,128,256})for(auto counts:{std::pair{gpus,0},std::pair{0,4},std::pair{gpus,4},std::pair{1,0},std::pair{0,1}})
                if(!selected_batch || b==selected_batch)tasks.push_back({counts.first,counts.second,b});
            if(memory)tasks.erase(std::remove_if(tasks.begin(),tasks.end(),[](const Task &t){return !t.gpu || !t.cpu;}),tasks.end());
            std::barrier begin_barrier(workers+1),end_barrier(workers+1);
            int active_gpu=gpus,active_cpu=4,batch=8,warm_iterations=0;
            bool stop=false;Clock::time_point deadline;
            std::atomic_bool failed=false;
            std::vector<std::uint64_t> completed(workers,0);
            std::vector<int> affinity_ok(workers,0);
            std::vector<std::thread> threads;
            for(int w=0;w<workers;++w)threads.emplace_back([&,w]{
                GROUP_AFFINITY a{};a.Group=0;a.Mask=static_cast<KAFFINITY>(1)<<((8+2*w)%64);
                affinity_ok[w]=SetThreadGroupAffinity(GetCurrentThread(),&a,nullptr)?1:0;
                for(;;) {
                    begin_barrier.arrive_and_wait();if(stop)break;
                    completed[w]=0;
                    const bool active=w<gpus?w<active_gpu:w-gpus<active_cpu;
                    if(active)try {
                        if(warm_iterations) {
                            for(int i=0;i<warm_iterations;++i)models[w]->predict_batch(
                                std::span<const ibeamcore::Experiment>(inputs).first(batch),std::span<ibeamcore::simulation::Result>(outputs[w]).first(batch));
                        } else {
                            while(Clock::now()<deadline) {
                                models[w]->predict_batch(std::span<const ibeamcore::Experiment>(inputs).first(batch),
                                    std::span<ibeamcore::simulation::Result>(outputs[w]).first(batch));
                                ++completed[w];
                            }
                        }
                    } catch(const std::exception &){failed=true;}
                    end_barrier.arrive_and_wait();
                }
            });
            auto execute=[&](Task task,int warm){
                active_gpu=task.gpu;active_cpu=task.cpu;batch=task.batch;warm_iterations=warm;
                auto start=Clock::now();deadline=start+std::chrono::seconds(2);
                begin_barrier.arrive_and_wait();end_barrier.arrive_and_wait();
                return std::chrono::duration<double>(Clock::now()-start).count();
            };
            auto shutdown=[&]{stop=true;begin_barrier.arrive_and_wait();for(auto &t:threads)t.join();};
            try {
                std::ofstream csv(out/"hybrid.csv");csv<<std::setprecision(12);
                csv<<"gpu_instances,cpu_instances,batch_per_instance,repetition,elapsed_seconds,gpu_spectra,cpu_spectra,total_spectra,aggregate_spectra_per_second\n";
                for(auto task:tasks)execute(task,15);
                std::mt19937 rng(4051);
                for(int round=0;round<7;++round) {
                    std::shuffle(tasks.begin(),tasks.end(),rng);
                    for(auto task:tasks) {
                        execute(task,3);double seconds=execute(task,0);
                        if(memory){auto info=memory->read();memory_csv<<gpus<<','<<4<<','<<info.total<<','<<info.used<<','<<info.free<<std::endl;}
                        if(failed)throw std::runtime_error("Hybrid inference worker failed");
                        std::uint64_t gs=0,cs=0;
                        for(int w=0;w<workers;++w)(w<gpus?gs:cs)+=completed[w]*task.batch;
                        csv<<task.gpu<<','<<task.cpu<<','<<task.batch<<','<<round<<','<<seconds<<','<<gs<<','<<cs<<','<<gs+cs<<','<<(gs+cs)/seconds<<'\n';csv.flush();
                    }
                    std::cout<<"Hybrid randomized round "<<round+1<<"/7 complete"<<std::endl;
                }
                shutdown();
                std::ofstream meta(out/"hybrid_metadata.json");
                meta<<"{\"complete\":true,\"resident_gpu_instances\":"<<gpus<<",\"resident_cpu_instances\":4,\"cpu_intra_threads_per_instance\":"<<cpu_threads<<",\"tf32\":false,\"warmup_steps_per_condition\":15,\"rewarm_steps_per_block\":3,\"target_seconds\":2,\"repetitions\":7,\"randomized_order_seed\":4051,\"maximum_relative_l1_between_instances\":"<<agreement<<",\"worker_affinity_success\":[";
                for(int w=0;w<workers;++w)meta<<(w?",":"")<<affinity_ok[w];
                meta<<"],\"worker_logical_processors\":[";
                for(int w=0;w<workers;++w)meta<<(w?",":"")<<(8+2*w)%64;
                meta<<"],\"input_layers\":8,\"output_channels\":5995}\n";
                return 0;
            } catch(...){shutdown();throw;}
        }
        if(std::getenv("IBEAMLAB_BENCHMARK_CONCURRENT")) {
            const char *worker_setting=std::getenv("IBEAMLAB_BENCHMARK_WORKERS");
            const int workers=worker_setting?std::atoi(worker_setting):4;
            if(workers!=4 && workers!=8)throw std::runtime_error("Concurrent workers must be 4 or 8");
            ibeamai::inference::InferenceOptions options;options.execution_provider=ibeamai::inference::ExecutionProvider::Cuda;
            options.intra_op_threads=1;options.inter_op_threads=1;options.allow_tf32=false;
            std::vector<std::unique_ptr<ibeamai::inference::ForwardModel>> models;
            std::vector<std::vector<ibeamcore::simulation::Result>> outputs(workers);
            double agreement=0;
            for(int w=0;w<workers;++w) {
                models.push_back(std::make_unique<ibeamai::inference::ForwardModel>(package,options));
                outputs[w].resize(n);models[w]->predict_batch(inputs,outputs[w]);
                if(w)for(std::size_t i=0;i<n;++i) {
                    double error=0,total=0;
                    for(std::size_t j=0;j<outputs[0][i].spectra[0].counts.size();++j) {
                        const double a=outputs[0][i].spectra[0].counts[j];
                        error+=std::abs(a-outputs[w][i].spectra[0].counts[j]);total+=a;
                    }
                    agreement=std::max(agreement,error/total);
                }
            }
            if(agreement>1e-4)throw std::runtime_error("Concurrent-session agreement failed");
            struct Task{int active,batch;};
            std::vector<int> active_counts{1,4};if(workers==8)active_counts.push_back(8);
            std::vector<Task> tasks;for(int active:active_counts)for(int batch:{8,16,32,64,128,256})tasks.push_back({active,batch});
            std::barrier start_barrier(workers+1),finish_barrier(workers+1);
            int active=1,batch=8,iterations=1;bool stop=false;
            std::atomic_bool failed=false;std::vector<std::string> errors(workers);
            // Avoid vector<bool> writes in workers: each slot uses its own ordinary integer.
            std::vector<int> pinned_workers(workers,0);
            std::vector<double> checksums(workers,0);
            std::vector<std::thread> threads;
            for(int w=0;w<workers;++w)threads.emplace_back([&,w]{
                GROUP_AFFINITY a{};a.Group=0;a.Mask=static_cast<KAFFINITY>(1)<<(8+2*w);
                pinned_workers[w]=SetThreadGroupAffinity(GetCurrentThread(),&a,nullptr)?1:0;
                for(;;) {
                    start_barrier.arrive_and_wait();if(stop)break;
                    if(w<active)try {
                        for(int i=0;i<iterations;++i)
                            models[w]->predict_batch(std::span<const ibeamcore::Experiment>(inputs).first(batch),
                                std::span<ibeamcore::simulation::Result>(outputs[w]).first(batch));
                        checksums[w]=outputs[w][0].spectra[0].counts[100];
                    } catch(const std::exception &e){errors[w]=e.what();failed=true;}
                    finish_barrier.arrive_and_wait();
                }
            });
            auto execute=[&](Task task,int repeat){
                active=task.active;batch=task.batch;iterations=repeat;
                auto begin=Clock::now();start_barrier.arrive_and_wait();finish_barrier.arrive_and_wait();
                return std::chrono::duration<double>(Clock::now()-begin).count();
            };
            auto shutdown=[&]{stop=true;start_barrier.arrive_and_wait();for(auto &thread:threads)thread.join();};
            try {
                std::ofstream csv(out/"concurrent.csv");csv<<std::setprecision(12);
                csv<<"active_instances,batch_per_instance,repetition,iterations_per_worker,elapsed_seconds,aggregate_spectra_per_second,seconds_per_parallel_step\n";
                for(auto task:tasks)execute(task,15);
                std::mt19937 rng(3079);
                for(int round=0;round<7;++round) {
                    std::shuffle(tasks.begin(),tasks.end(),rng);
                    for(auto task:tasks) {
                        execute(task,3);const double probe=execute(task,1);
                        const int count=std::clamp(static_cast<int>(.5/probe),1,128);
                        const double elapsed=execute(task,count);
                        if(failed)throw std::runtime_error("Worker inference failed");
                        csv<<task.active<<','<<task.batch<<','<<round<<','<<count<<','<<elapsed<<','
                            <<static_cast<double>(task.active)*task.batch*count/elapsed<<','<<elapsed/count<<'\n';csv.flush();
                    }
                    std::cout<<"Concurrent GPU randomized round "<<round+1<<"/7 complete"<<std::endl;
                }
                shutdown();
                std::ofstream meta(out/"concurrent_metadata.json");
                meta<<"{\"complete\":true,\"resident_instances\":"<<workers<<",\"active_instance_counts\":[";
                for(std::size_t i=0;i<active_counts.size();++i)meta<<(i?",":"")<<active_counts[i];
                meta<<"],\"tf32\":false,\"cpu_intra_threads_per_instance\":1,\"warmup_steps_per_condition\":15,\"rewarm_steps_per_block\":3,\"randomized_order_seed\":3079,\"repetitions\":7,\"maximum_relative_l1_between_instances\":"<<agreement<<",\"worker_affinity_success\":[";
                for(int w=0;w<workers;++w)meta<<(w?",":"")<<pinned_workers[w];
                meta<<"],\"worker_logical_processors\":[";
                for(int w=0;w<workers;++w)meta<<(w?",":"")<<8+2*w;
                meta<<"],\"input_layers\":8,\"output_channels\":5995}\n";
                return 0;
            } catch(...){shutdown();throw;}
        }
        if(std::getenv("IBEAMLAB_BENCHMARK_DIAGNOSTIC")) {
            std::ofstream diagnostic(out/"diagnostic.csv");diagnostic<<std::setprecision(12);
            diagnostic<<"tf32,scope,batch,repetition,iterations,elapsed_seconds,seconds_per_batch,spectra_per_second\n";
            struct Task {int batch;ibeamai::inference::PredictionDomain domain;};
            std::vector<Task> tasks;
            for(int batch:{8,16,32,64,128,256})
                for(auto domain:{ibeamai::inference::PredictionDomain::Reference,ibeamai::inference::PredictionDomain::Measurement})
                    tasks.push_back({batch,domain});
            for(bool tf32:{false,true}) {
                ibeamai::inference::InferenceOptions options;options.execution_provider=ibeamai::inference::ExecutionProvider::Cuda;
                options.intra_op_threads=1;options.inter_op_threads=1;options.allow_tf32=tf32;
                ibeamai::inference::ForwardModel model(package,options);
                std::vector<ibeamcore::simulation::Result> outputs(n);
                auto run=[&](const Task &task) {
                    model.predict_batch(std::span<const ibeamcore::Experiment>(inputs).first(task.batch),
                        std::span<ibeamcore::simulation::Result>(outputs).first(task.batch),task.domain);
                };
                for(const auto &task:tasks)for(int i=0;i<15;++i)run(task);
                std::mt19937 rng(2117);
                for(int repeat=0;repeat<7;++repeat) {
                    std::shuffle(tasks.begin(),tasks.end(),rng);
                    for(const auto &task:tasks) {
                        for(int i=0;i<3;++i)run(task);
                        auto start=Clock::now();run(task);
                        double probe=std::chrono::duration<double>(Clock::now()-start).count();
                        int iterations=std::clamp(static_cast<int>(.35/probe),1,256);
                        start=Clock::now();for(int i=0;i<iterations;++i)run(task);
                        const double elapsed=std::chrono::duration<double>(Clock::now()-start).count();
                        const double batch_time=elapsed/iterations;
                        checksum_value=checksum_value+outputs[0].spectra[0].counts[100];
                        diagnostic<<tf32<<','<<(task.domain==ibeamai::inference::PredictionDomain::Reference?"reference":"full")<<','
                            <<task.batch<<','<<repeat<<','<<iterations<<','<<elapsed<<','<<batch_time<<','<<task.batch/batch_time<<'\n';
                        diagnostic.flush();
                    }
                    std::cout<<"GPU diagnostic TF32="<<tf32<<", randomized round "<<repeat+1<<"/7 complete"<<std::endl;
                }
            }
            std::ofstream meta(out/"diagnostic_metadata.json");
            meta<<"{\"complete\":true,\"main_thread_pinned_group0_cpu8\":"<<(pinned?"true":"false")
                <<",\"warmup_calls_per_shape\":15,\"rewarm_calls_per_block\":3,\"repetitions\":7,\"randomized_order_seed\":2117,\"layers\":8}\n";
            return 0;
        }
        std::ofstream csv(out/"timings.csv");csv<<std::setprecision(12);
        csv<<"provider,cpu_intra_threads,batch,repetition,iterations,elapsed_seconds,seconds_per_batch,spectra_per_second\n";
        std::ofstream checks(out/"agreement.csv");checks<<"provider,batch,maximum_relative_l1_vs_cpu1\n";
        std::vector<std::vector<double>> cpu_reference;
        constexpr int warmup=5,repetitions=7;
        struct Config{const char *name;ibeamai::inference::ExecutionProvider provider;int threads;};
        const Config configs[]={{"cpu_1thread",ibeamai::inference::ExecutionProvider::Cpu,1},
            {"cpu_8threads",ibeamai::inference::ExecutionProvider::Cpu,8},{"cuda",ibeamai::inference::ExecutionProvider::Cuda,1}};
        for(const auto &config:configs) {
            ibeamai::inference::InferenceOptions options;options.execution_provider=config.provider;
            options.intra_op_threads=config.threads;options.inter_op_threads=1;
            options.device_id=0;options.allow_tf32=false;options.apply_pileup=true;
            ibeamai::inference::ForwardModel model(package,options);
            std::vector<ibeamcore::simulation::Result> outputs(n);
            const auto run=[&](int batch) {
                model.predict_batch(std::span<const ibeamcore::Experiment>(inputs).first(batch),
                                    std::span<ibeamcore::simulation::Result>(outputs).first(batch));
            };
            run(256);
            double maximum_error=0;
            if(config.provider==ibeamai::inference::ExecutionProvider::Cpu && config.threads==1) {
                for(auto &r:outputs)cpu_reference.push_back(r.spectra.at(0).counts);
            } else {
                for(std::size_t i=0;i<n;++i) {
                    double error=0,total=0;
                    if(outputs[i].spectra.at(0).counts.size()!=cpu_reference[i].size())throw std::runtime_error("Output shape mismatch");
                    for(std::size_t j=0;j<cpu_reference[i].size();++j) {
                        error+=std::abs(outputs[i].spectra[0].counts[j]-cpu_reference[i][j]);total+=cpu_reference[i][j];
                    }
                    maximum_error=std::max(maximum_error,error/total);
                }
                if(maximum_error>1e-4)throw std::runtime_error("Provider agreement failed");
            }
            for(int batch:{8,16,32,64,128,256}) {
                for(int w=0;w<warmup;++w)run(batch);
                double shape_error=0;
                for(int i=0;i<batch;++i) {
                    double error=0,total=0;
                    for(std::size_t j=0;j<cpu_reference[i].size();++j) {
                        error+=std::abs(outputs[i].spectra[0].counts[j]-cpu_reference[i][j]);total+=cpu_reference[i][j];
                    }
                    shape_error=std::max(shape_error,error/total);
                }
                if(shape_error>1e-4)throw std::runtime_error("Batch-size agreement failed");
                checks<<config.name<<','<<batch<<','<<shape_error<<'\n';checks.flush();
                auto start=Clock::now();run(batch);
                const double probe=std::chrono::duration<double>(Clock::now()-start).count();
                const int iterations=std::clamp(static_cast<int>(.3/probe),1,128);
                std::vector<double> times;
                for(int repeat=0;repeat<repetitions;++repeat) {
                    start=Clock::now();
                    for(int i=0;i<iterations;++i)run(batch);
                    const double elapsed=std::chrono::duration<double>(Clock::now()-start).count();
                    // Native Session::run returns host outputs; GPU work and copies have completed.
                    checksum_value=checksum_value+outputs[0].spectra[0].counts[100];
                    const double batch_time=elapsed/iterations;times.push_back(batch_time);
                    csv<<config.name<<','<<config.threads<<','<<batch<<','<<repeat<<','<<iterations<<','<<elapsed<<','<<batch_time<<','<<batch/batch_time<<'\n';csv.flush();
                }
                std::sort(times.begin(),times.end());const double median=times[times.size()/2];
                std::cout<<config.name<<" batch "<<batch<<": "<<batch/median<<" spectra/s; "<<median*1000<<" ms/batch"<<std::endl;
            }
        }
        std::ofstream meta(out/"native_metadata.json");
        meta<<"{\"complete\":true,\"main_thread_pinned_group0_cpu8\":"<<(pinned?"true":"false")
            <<",\"warmup_calls_per_shape\":"<<warmup<<",\"repetitions\":"<<repetitions
            <<",\"layers\":"<<layers<<",\"input_channels\":2998,\"output_channels\":"<<cpu_reference[0].size()
            <<",\"tf32\":false,\"msvc_full_version\":"<<_MSC_FULL_VER<<"}\n";
        return 0;
    } catch(const std::exception &e){std::cerr<<e.what()<<std::endl;return 1;}
}
