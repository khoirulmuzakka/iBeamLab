#include <ibeamai/inference/models.h>
#include <ibeamai/processing/transforms.h>
#include "session.h"
#include <windows.h>
#include <algorithm>
#include <atomic>
#include <barrier>
#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <thread>

using Clock=std::chrono::steady_clock;
struct Memory {
 struct Info {unsigned long long total,free,used;};
 HMODULE library=LoadLibraryW(L"nvml.dll");void* device=nullptr;
 using Init=int(*)();using Handle=int(*)(unsigned,void**);using Query=int(*)(void*,Info*);Query query=nullptr;
 Memory(){if(!library)throw std::runtime_error("NVML not available");auto init=(Init)GetProcAddress(library,"nvmlInit_v2");auto handle=(Handle)GetProcAddress(library,"nvmlDeviceGetHandleByIndex_v2");query=(Query)GetProcAddress(library,"nvmlDeviceGetMemoryInfo");if(!init||!handle||!query||init()!=0||handle(0,&device)!=0)throw std::runtime_error("NVML initialization failed");}
 Info read(){Info v{};if(query(device,&v)!=0)throw std::runtime_error("NVML query failed");return v;}
};
double cpu_time(){FILETIME c,e,k,u;GetProcessTimes(GetCurrentProcess(),&c,&e,&k,&u);ULARGE_INTEGER a,b;a.LowPart=k.dwLowDateTime;a.HighPart=k.dwHighDateTime;b.LowPart=u.dwLowDateTime;b.HighPart=u.dwHighDateTime;return (a.QuadPart+b.QuadPart)*1e-7;}
int main(int argc,char**argv){try{
 if(argc!=11)throw std::runtime_error("package samples cpus gpus threads scope output seconds blocks warmup");
 int cpus=std::stoi(argv[3]),gpus=std::stoi(argv[4]),nt=std::stoi(argv[5]),blocks=std::stoi(argv[9]),warmup=std::stoi(argv[10]);const int workers=cpus+gpus;const std::string scope=argv[6];const double duration=std::stod(argv[8]);
 if(cpus<0||gpus<0||workers<1||nt<1||blocks<1||duration<=0)throw std::runtime_error("Invalid configuration");
 auto package=ibeamai::model::Package::open(argv[1]);const auto& f=std::get<ibeamai::model::ForwardModelMetadata>(package.metadata.model);const auto& schema=std::get<ibeamai::model::LayerInputSchema>(f.input_preparation);
 std::ifstream input(argv[2],std::ios::binary);uint64_t n,l,e;input.read((char*)&n,8);input.read((char*)&l,8);input.read((char*)&e,8);if(n!=256||l!=8||e!=13)throw std::runtime_error("Input dimensions");
 std::vector<double>t(n*l),c(n*l*e);input.read((char*)t.data(),t.size()*8);input.read((char*)c.data(),c.size()*8);if(!input)throw std::runtime_error("Input read");
 constexpr int batch=128;std::vector<ibeamcore::Experiment> inputs(batch);std::vector<float>x(batch*l*e);
 for(int b=0;b<batch;++b){auto& a=inputs[b];a.setup=f.reference_setup;auto&m=a.setup.measurements[0];m.acquisition.particlesSr=1e12;m.acquisition.realTime=160.2176634;m.acquisition.liveTime=.8*m.acquisition.realTime;a.sample.layers.resize(l);
 for(size_t j=0;j<l;++j){auto& layer=a.sample.layers[j];layer.thickness=t[b*l+j];for(size_t k=0;k<e;++k){layer.species.push_back({schema.elements[k],c[(b*l+j)*e+k],{}});x[(b*l+j)*e+k]=float(t[b*l+j]*c[(b*l+j)*e+k]);}}}
 ibeamai::processing::TransformPlan input_transform(f.input_transform,e);for(size_t i=0;i<x.size();i+=e)input_transform.apply(std::span<float>(x).subspan(i,e));
 struct Worker{std::unique_ptr<ibeamai::inference::ForwardModel> model;std::unique_ptr<ibeamai::inference::detail::Session> graph;std::vector<ibeamcore::simulation::Result> output;std::vector<float> raw;std::string selected;double agreement=0;void run(const std::vector<ibeamcore::Experiment>&in,const std::vector<float>&x,size_t l){if(model)model->predict_batch(in,output);else graph->run(x,raw,128,l);}};
 std::vector<GROUP_AFFINITY> placements(workers);
 const std::string placement=std::getenv("IBEAMLAB_BENCH_PLACEMENT")?std::getenv("IBEAMLAB_BENCH_PLACEMENT"):"groups";
 std::vector<GROUP_AFFINITY> primary,siblings;
 if(placement=="physical" || placement=="gpu_reserved"){
  DWORD bytes=0;GetLogicalProcessorInformationEx(RelationProcessorCore,nullptr,&bytes);std::vector<std::byte> data(bytes);
  if(!GetLogicalProcessorInformationEx(RelationProcessorCore,reinterpret_cast<SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(data.data()),&bytes))throw std::runtime_error("Cannot read CPU topology");
  for(size_t offset=0;offset<bytes;){auto* info=reinterpret_cast<SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(data.data()+offset);bool first=true;
   for(WORD g=0;g<info->Processor.GroupCount;++g){auto affinity=info->Processor.GroupMask[g];for(int bit=0;bit<64;++bit)if(affinity.Mask&(KAFFINITY(1)<<bit)){affinity.Mask=KAFFINITY(1)<<bit;if(first){primary.push_back(affinity);first=false;}else siblings.push_back(affinity);affinity=info->Processor.GroupMask[g];}}
   offset+=info->Size;
  }
  primary.insert(primary.end(),siblings.begin(),siblings.end());
 }
 for(int w=0;w<workers;++w){auto& a=placements[w];a.Group=placement=="backend"?(w<cpus?GetActiveProcessorGroupCount()-1:0):w%GetActiveProcessorGroupCount();a.Mask=~KAFFINITY(0);if(placement=="physical")a=primary.at(w%primary.size());
  if(placement=="gpu_reserved"){
   const auto cores=primary.size()-siblings.size();
   if(static_cast<size_t>(cpus)>=cores)throw std::runtime_error("GPU-reserved placement needs spare physical cores");
   if(w<cpus)a=primary.at(w);
   else{const auto available=cores-cpus;const auto ordinal=static_cast<size_t>(w-cpus);const auto core=cpus+ordinal%available;a=ordinal/available%2==0?primary.at(core):siblings.at(core);}
  }}
 std::vector<Worker> contexts(workers);std::unique_ptr<Memory> memory;if(gpus)memory=std::make_unique<Memory>();unsigned long long initial_used=memory?memory->read().used:0;
 std::vector<double> reference;
 auto initialize=[&](int w){
auto affinity=placements[w];if(!SetThreadGroupAffinity(GetCurrentThread(),&affinity,nullptr))throw std::runtime_error("Worker affinity failed");
 auto&ctx=contexts[w];ibeamai::inference::InferenceOptions opt;opt.execution_provider=w<cpus?ibeamai::inference::ExecutionProvider::Cpu:inference::ExecutionProvider::Cuda;opt.intra_op_threads=w<cpus?nt:1;opt.allow_tf32=false;
 if(scope=="full"){ctx.model=std::make_unique<ibeamai::inference::ForwardModel>(package,opt);ctx.output.resize(batch);ctx.selected=ctx.model->options().graph_variant==ibeamai::inference::GraphVariant::CpuTiled?"cpu_tiled":"default";}else{ctx.graph=std::make_unique<ibeamai::inference::detail::Session>(package,opt);ctx.raw.resize(batch*package.metadata.output_width());ctx.selected=ctx.graph->options().graph_variant==ibeamai::inference::GraphVariant::CpuTiled?"cpu_tiled":"default";}
 if(ctx.selected!=(w<cpus&&nt==1?"cpu_tiled":"default"))throw std::runtime_error("Unexpected variant selection");
 ctx.run(inputs,x,l);

 };
 std::vector<std::exception_ptr> errors(workers);
 std::vector<std::thread> initializers;
 const bool serial_init=std::getenv("IBEAMLAB_BENCH_SERIAL_INIT")!=nullptr;
 for(int w=0;w<cpus;++w){initializers.emplace_back([&,w]{try{initialize(w);}catch(...){errors[w]=std::current_exception();}});if(serial_init)initializers.back().join();}
 if(!serial_init)for(auto& thread:initializers)thread.join();
 for(const auto& error:errors)if(error)std::rethrow_exception(error);
 for(int w=cpus;w<workers;++w){
  if(memory->read().free<1536ull*1024*1024){std::cout<<"MEMORY_LIMIT";return 3;}
  std::thread initializer([&,w]{try{initialize(w);}catch(...){errors[w]=std::current_exception();}});initializer.join();
  if(errors[w])std::rethrow_exception(errors[w]);
 }
 for(int w=0;w<workers;++w){
 auto&ctx=contexts[w];std::vector<double>values;if(ctx.model)for(const auto&r:ctx.output)values.insert(values.end(),r.spectra[0].counts.begin(),r.spectra[0].counts.end());else values.assign(ctx.raw.begin(),ctx.raw.end());
 if(w==0)reference=values;else{double delta=0,total=0;for(size_t j=0;j<values.size();++j){delta+=std::abs(values[j]-reference[j]);total+=std::abs(reference[j]);}ctx.agreement=delta/total;if(ctx.agreement>1e-4)throw std::runtime_error("Cross-instance prediction disagreement");}
 }
 std::barrier gate(workers+1),ready(workers+1);std::vector<std::thread>pool;std::vector<uint64_t>counts(workers);Clock::time_point deadline;std::atomic_bool stop=false,failed=false;
 for(int w=0;w<workers;++w)pool.emplace_back([&,w]{auto affinity=placements[w];if(!SetThreadGroupAffinity(GetCurrentThread(),&affinity,nullptr))throw std::runtime_error("Worker affinity failed");for(int i=1;i<warmup;++i)contexts[w].run(inputs,x,l);ready.arrive_and_wait();for(;;){gate.arrive_and_wait();if(stop)break;counts[w]=0;try{while(Clock::now()<deadline){contexts[w].run(inputs,x,l);++counts[w];}}catch(...){failed=true;}gate.arrive_and_wait();}});
 std::ofstream out(argv[7]);out<<std::setprecision(12)<<"cpus,gpus,cpu_threads,scope,block,seconds,cpu_spectra_s,gpu_spectra_s,spectra_s,cpu_percent,gpu_extra_bytes,max_relative_l1,placement,initialization\n";
 ready.arrive_and_wait();
 for(int b=0;b<blocks;++b){auto start=Clock::now();deadline=start+std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(duration));double cpu=cpu_time();gate.arrive_and_wait();gate.arrive_and_wait();double sec=std::chrono::duration<double>(Clock::now()-start).count();cpu=cpu_time()-cpu;uint64_t cs=0,gs=0;double err=0;for(int w=0;w<workers;++w){(w<cpus?cs:gs)+=counts[w]*batch;err=std::max(err,contexts[w].agreement);}out<<cpus<<','<<gpus<<','<<nt<<','<<scope<<','<<b<<','<<sec<<','<<cs/sec<<','<<gs/sec<<','<<(cs+gs)/sec<<','<<100*cpu/sec/128<<','<<(memory?memory->read().used-initial_used:0)<<','<<err<<','<<placement<<','<<(serial_init?"serial":"parallel")<<std::endl;}
 stop=true;gate.arrive_and_wait();for(auto&th:pool)th.join();if(failed)throw std::runtime_error("Inference worker failed");return 0;
 }catch(const std::exception&ex){std::cerr<<ex.what()<<std::endl;return 1;}}
