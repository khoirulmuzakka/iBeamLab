#include <ibeamai/inference/models.h>
#include "session.h"
#include <windows.h>
#include <algorithm>
#include <atomic>
#include <barrier>
#include <chrono>
#include <fstream>
#include <cstring>
#include <iostream>
#include <iomanip>
#include <thread>
#include <vector>

using Clock=std::chrono::steady_clock;
thread_local double diagnostic_graph_seconds=0;
double cpu_seconds(){FILETIME c,e,k,u;GetProcessTimes(GetCurrentProcess(),&c,&e,&k,&u);ULARGE_INTEGER a,b;a.LowPart=k.dwLowDateTime;a.HighPart=k.dwHighDateTime;b.LowPart=u.dwLowDateTime;b.HighPart=u.dwHighDateTime;return (a.QuadPart+b.QuadPart)*1e-7;}
int main(int argc,char**argv){try{
 if(argc!=9)throw std::runtime_error("package samples workers threads placement scope output seconds");
 const int cpu_workers=std::stoi(argv[3]),gpu_workers=std::getenv("CPU_DIAG_GPUS")?std::stoi(std::getenv("CPU_DIAG_GPUS")):0,workers=cpu_workers+gpu_workers,nt=std::stoi(argv[4]);const std::string placement=argv[5],scope=argv[6];const double duration=std::stod(argv[8]);
 auto package=ibeamai::model::Package::open(argv[1]);const auto original_package=package;
 if(const char* export_graph=std::getenv("CPU_DIAG_EXPORT")){std::ofstream g(export_graph,std::ios::binary);g.write(reinterpret_cast<const char*>(package.graph.data()),package.graph.size());}
 if(const char* override_graph=std::getenv("CPU_DIAG_GRAPH")){std::ifstream g(override_graph,std::ios::binary);if(!g)throw std::runtime_error("Cannot open diagnostic graph");std::vector<char> bytes((std::istreambuf_iterator<char>(g)),{});package.graph.resize(bytes.size());std::memcpy(package.graph.data(),bytes.data(),bytes.size());}

 if(const char* save=std::getenv("CPU_DIAG_PACKAGE_OUT"))package.write(save);
 const auto& f=std::get<ibeamai::model::ForwardModelMetadata>(package.metadata.model);
 const auto& schema=std::get<ibeamai::model::LayerInputSchema>(f.input_preparation);
 std::ifstream in(argv[2],std::ios::binary);uint64_t n,l,e;in.read((char*)&n,8);in.read((char*)&l,8);in.read((char*)&e,8);
 if(n!=256||l!=8||e!=13)throw std::runtime_error("input shape");
 std::vector<double> t(n*l),c(n*l*e);in.read((char*)t.data(),t.size()*8);in.read((char*)c.data(),c.size()*8);if(!in)throw std::runtime_error("input read");
 const int batch=std::getenv("CPU_DIAG_BATCH")?std::stoi(std::getenv("CPU_DIAG_BATCH")):128;std::vector<ibeamcore::Experiment> inputs(batch);
 std::vector<float>x(batch*l*e);for(int b=0;b<batch;++b){auto& a=inputs[b];a.setup=f.reference_setup;auto& m=a.setup.measurements[0];m.acquisition.particlesSr=1e12;m.acquisition.realTime=160.2176634;m.acquisition.liveTime=.8*m.acquisition.realTime;a.sample.layers.resize(l);
 for(size_t j=0;j<l;++j){auto& layer=a.sample.layers[j];layer.thickness=t[b*l+j];for(size_t k=0;k<e;++k){layer.species.push_back({schema.elements[k],c[(b*l+j)*e+k],{}});x[(b*l+j)*e+k]=(float)(t[b*l+j]*c[(b*l+j)*e+k]*.0001);}}}
 std::barrier gate(workers+1);std::atomic_bool failed=false;std::vector<uint64_t>counts(workers);std::vector<double>graph(workers),check(workers);std::vector<std::thread> pool;Clock::time_point deadline;
 for(int w=0;w<workers;++w)pool.emplace_back([&,w]{try{
  if(placement!="os"){GROUP_AFFINITY a{};a.Group=(placement=="spread"?w%GetActiveProcessorGroupCount():0);a.Mask=~KAFFINITY(0);if(!SetThreadGroupAffinity(GetCurrentThread(),&a,nullptr))throw std::runtime_error("affinity failed");}
  const bool gpu=w>=cpu_workers;const auto& worker_package=gpu?original_package:package;
  ibeamai::inference::InferenceOptions opt;opt.intra_op_threads=gpu?1:nt;opt.inter_op_threads=1;opt.execution_provider=gpu?ibeamai::inference::ExecutionProvider::Cuda:inference::ExecutionProvider::Cpu;opt.allow_tf32=false;
  std::unique_ptr<ibeamai::inference::ForwardModel> model;std::unique_ptr<ibeamai::inference::detail::Session> session;
  if(scope=="graph")session=std::make_unique<ibeamai::inference::detail::Session>(worker_package,opt);else model=std::make_unique<ibeamai::inference::ForwardModel>(worker_package,opt);
  std::vector<ibeamcore::simulation::Result> output(batch);std::vector<float>y(batch*package.metadata.output_width());
  auto run=[&]{if(session)session->run(x,y,batch,l);else model->predict_batch(inputs,output,scope=="reference"?ibeamai::inference::PredictionDomain::Reference:inference::PredictionDomain::Measurement);};
  for(int i=0;i<3;++i)run();
  if(w==0 && std::getenv("CPU_DIAG_OUTPUT") && model){std::ofstream dump(std::getenv("CPU_DIAG_OUTPUT"),std::ios::binary);for(const auto& row:output)for(const auto& sp:row.spectra)dump.write(reinterpret_cast<const char*>(sp.counts.data()),sp.counts.size()*sizeof(double));}

  gate.arrive_and_wait();
  for(int round=0;round<3;++round){gate.arrive_and_wait();diagnostic_graph_seconds=0;counts[w]=0;while(Clock::now()<deadline){run();++counts[w];}graph[w]=diagnostic_graph_seconds;check[w]=session?y[100]:output[0].spectra[0].counts[100];gate.arrive_and_wait();}
  gate.arrive_and_wait();
 }catch(const std::exception&ex){std::cerr<<ex.what()<<std::endl;failed=true;std::terminate();}});
 std::ofstream out(argv[7]);out<<std::setprecision(12)<<"workers,threads,placement,scope,no_spin,batch,round,wall_s,spectra_s,cpu_percent,graph_wall_per_batch_ms,other_wall_per_batch_ms,checksum,cpu_instances,gpu_instances,cpu_spectra_s,gpu_spectra_s\n";
 gate.arrive_and_wait();
 for(int r=0;r<3;++r){const auto begin=Clock::now();deadline=begin+std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(duration));double cpu=cpu_seconds();gate.arrive_and_wait();gate.arrive_and_wait();double wall=std::chrono::duration<double>(Clock::now()-begin).count();cpu=cpu_seconds()-cpu;uint64_t total=0;double gs=0,ch=0;for(int w=0;w<workers;++w){total+=counts[w];gs+=graph[w];ch+=check[w];}
 out<<workers<<','<<nt<<','<<placement<<','<<scope<<','<<(std::getenv("CPU_DIAG_NO_SPIN")?1:0)<<','<<batch<<','<<r<<','<<wall<<','<<total*batch/wall<<','<<100*cpu/wall/128<<','<<1000*gs/total<<','<<1000*(wall*workers-gs)/total<<','<<ch<<','<<cpu_workers<<','<<gpu_workers<<','<<([&]{uint64_t n=0;for(int w=0;w<cpu_workers;++w)n+=counts[w];return n*batch/wall;})()<<','<<([&]{uint64_t n=0;for(int w=cpu_workers;w<workers;++w)n+=counts[w];return n*batch/wall;})()<<std::endl;}
 gate.arrive_and_wait();for(auto&th:pool)th.join();return failed?1:0;
 }catch(const std::exception&ex){std::cerr<<ex.what();return 1;}}
