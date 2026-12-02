#include <windows.h>
#include <vector>
#include <thread>
#include <barrier>
#include <chrono>
#include <iostream>
#include <atomic>
using Clock=std::chrono::steady_clock;
__declspec(noinline) void triad(float* __restrict a,const float* __restrict b,const float* __restrict c,size_t n){for(size_t i=0;i<n;++i)a[i]=b[i]+3.f*c[i];}
int main(){for(int workers:{1,4,8,24}){std::barrier gate(workers+1);std::vector<std::thread> pool;std::vector<size_t> count(workers);std::vector<float>check(workers);Clock::time_point deadline;constexpr size_t n=16*1024*1024;
 for(int w=0;w<workers;++w)pool.emplace_back([&,w]{GROUP_AFFINITY a{};a.Group=w%GetActiveProcessorGroupCount();a.Mask=~KAFFINITY(0);SetThreadGroupAffinity(GetCurrentThread(),&a,nullptr);std::vector<float>x(n),y(n,1),z(n,2);triad(x.data(),y.data(),z.data(),n);gate.arrive_and_wait();for(int r=0;r<3;++r){gate.arrive_and_wait();count[w]=0;while(Clock::now()<deadline){triad(x.data(),y.data(),z.data(),n);++count[w];}check[w]=x[42];gate.arrive_and_wait();}gate.arrive_and_wait();});
 gate.arrive_and_wait();for(int r=0;r<3;++r){auto start=Clock::now();deadline=start+std::chrono::seconds(1);gate.arrive_and_wait();gate.arrive_and_wait();double sec=std::chrono::duration<double>(Clock::now()-start).count();size_t sum=0;for(auto v:count)sum+=v;std::cout<<workers<<','<<r<<','<<sum*n*3.*sizeof(float)/sec/1e9<<std::endl;}gate.arrive_and_wait();for(auto& t:pool)t.join();}}
