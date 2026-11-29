#include "snn/kernels.hpp"
#include "snn/temporal_tile.hpp"
#include <algorithm>
#include <cstdint>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
#ifdef SNN_GEM5
#include <gem5/m5ops.h>
#endif

namespace {
constexpr std::size_t NI=784, NO=256, T=16, W=8, K=98;
using Trace=std::vector<std::vector<float>>;

// Fixed weights and bias for all patterns; exact binary-fraction values.
snn::Layer make_layer() {
  snn::Layer layer{NI, NO, std::vector<float>(NI*NO), std::vector<float>(NO), 0.9F, 1.0F};
  std::mt19937 rng(20261129);
  for (auto& v : layer.weights) v = float(int(rng()%65)-32)/256.0F;
  for (auto& v : layer.bias) v = float(int(rng()%17)-8)/256.0F;
  return layer;
}

// Each timestep activates exactly 98/784 rows. Within each 8-step window,
// disjoint uses a partition, repeated reuses a subset, random samples afresh.
// All patterns have identical per-timestep density, dimensions and weights.
std::vector<Trace> make_traces(const std::string& pattern, std::size_t samples) {
  std::mt19937 rng(20261130);
  std::vector<Trace> traces(samples, Trace(T, std::vector<float>(NI,0.0F)));
  std::vector<std::size_t> order(NI);
  for (auto& trace : traces) {
    for (std::size_t t=0;t<T;t+=W) {
      std::iota(order.begin(),order.end(),0);
      std::shuffle(order.begin(),order.end(),rng);
      for (std::size_t j=0;j<W;++j) {
        if (pattern=="random" && j>0) std::shuffle(order.begin(),order.end(),rng);
        const auto offset=pattern=="disjoint"?j*K:0;
        for (std::size_t a=0;a<K;++a) trace[t+j][order[offset+a]]=1.0F;
      }
    }
  }
  return traces;
}

// Compute exact unique active rows per window outside the measured region.
std::uint64_t unique_rows(const std::vector<Trace>& traces) {
  std::uint64_t n=0;
  for (const auto& trace:traces)
    for (std::size_t t=0;t<T;t+=W)
      for (std::size_t i=0;i<NI;++i) {
        bool active=false;
        for (std::size_t j=0;j<W;++j) active|=trace[t+j][i]!=0;
        n+=active;
      }
  return n;
}

struct Result { std::vector<std::uint8_t> spikes; std::vector<float> state; };

// For each sample, reset state, then execute either one timestep at a time
// or eight-step tiles. The timed path includes event preparation, allocations,
// LIF and output emission, but not synthetic trace generation or verification.
Result infer(const snn::Layer& layer, const std::vector<float>& weights,
             const std::vector<Trace>& traces, const std::string& mode) {
  Result r;
  r.spikes.reserve(traces.size()*T*NO);
  r.state.reserve(traces.size()*NO);
  for (const auto& trace:traces) {
    snn::State state(NO);
    if (mode=="acc1") {
      for (const auto& x:trace) {
        auto y=snn::step_sparse_rvv_fused_m2(layer,weights,x,state,1);
        r.spikes.insert(r.spikes.end(),y.begin(),y.end());
      }
    } else {
      for (std::size_t t=0;t<T;t+=W) {
        auto y=snn::step_sparse_rvv_tile(layer,weights,trace.data()+t,W,state,W,2,mode=="shared",true);
        r.spikes.insert(r.spikes.end(),y.begin(),y.end());
      }
    }
    r.state.insert(r.state.end(),state.voltage.begin(),state.voltage.end());
  }
  return r;
}
} // namespace

int main(int argc,char** argv) {
  try {
    if (argc!=4) throw std::invalid_argument("Usage: snn_recurrence PATTERN MODE SAMPLES");
    const std::string pattern=argv[1],mode=argv[2];
    const auto samples=std::stoul(argv[3]);
    if ((pattern!="disjoint"&&pattern!="random"&&pattern!="repeated") ||
        (mode!="acc1"&&mode!="separate"&&mode!="shared") || !samples || samples>64)
      throw std::invalid_argument("Invalid recurrence benchmark argument");
    if (!snn::rvv_available()) throw std::runtime_error("RVV required");
    const auto layer=make_layer();
    const auto weights=snn::prepare_input_major_weights(layer);
    const auto traces=make_traces(pattern,samples);
    const auto unique=unique_rows(traces);
    const auto reference=infer(layer,weights,traces,"acc1");
    const auto checked=infer(layer,weights,traces,mode);
    if (checked.spikes!=reference.spikes || checked.state!=reference.state)
      throw std::runtime_error("Reference mismatch");
#ifdef SNN_GEM5
    m5_reset_stats(0,0);
#endif
    const auto measured=infer(layer,weights,traces,mode);
#ifdef SNN_GEM5
    m5_dump_stats(0,0);
#endif
    if (measured.spikes!=reference.spikes || measured.state!=reference.state)
      throw std::runtime_error("Measured reference mismatch");
    std::cout<<"reference_check=PASS pattern="<<pattern<<" mode="<<mode
             <<" samples="<<samples<<" events="<<samples*T*K<<" unique="<<unique
             <<" spike_checksum="<<std::accumulate(measured.spikes.begin(),measured.spikes.end(),std::uint64_t{0})<<'\n';
    return 0;
  } catch(const std::exception& e) { std::cerr<<e.what()<<'\n';return 1; }
}
