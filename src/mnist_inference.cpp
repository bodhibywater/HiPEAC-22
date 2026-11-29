#include "snn/kernels.hpp"
#include "snn/temporal.hpp"
#include "snn/temporal_tile.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef SNN_GEM5
#include <gem5/m5ops.h>
#endif

namespace {

// Each record is an MNIST image with exactly reproducible input spikes and
// precomputed PyTorch reference spikes for every hidden and output neuron.
struct Sample {
  std::uint8_t label = 0, expected_prediction = 0;
  std::vector<std::vector<float>> inputs_by_time;
  std::vector<std::uint8_t> expected_hidden, expected_output;
};

struct Workload {
  snn::Layer first, second;
  std::vector<float> first_input_major, second_input_major;
  std::vector<Sample> samples;
  std::uint32_t steps = 0;
  bool stored_input_major = false; // SNNMNST2 traces contain input-major weights.
};

struct Result {
  std::uint64_t hidden_spikes = 0, output_spikes = 0;
  std::uint64_t hidden_mismatches = 0, output_mismatches = 0, prediction_mismatches = 0;
  std::uint64_t correct_predictions = 0;
};

// A deliberately tiny binary reader: the export format is explicitly
// little-endian, and our supported x86-64/RISC-V Linux targets are little-endian.
template <typename T>
T read_scalar(std::ifstream& file) {
  T value{};
  if (!file.read(reinterpret_cast<char*>(&value), sizeof(value))) {
    throw std::runtime_error("Truncated MNIST trace header or sample");
  }
  return value;
}

// Read a tensor of exactly the declared dimensions and fail on a short file.
template <typename T>
std::vector<T> read_tensor(std::ifstream& file, std::size_t n) {
  if (n > std::numeric_limits<std::streamsize>::max() / sizeof(T)) {
    throw std::runtime_error("MNIST trace tensor exceeds supported size");
  }
  std::vector<T> values(n);
  if (!file.read(reinterpret_cast<char*>(values.data()),
                 static_cast<std::streamsize>(n * sizeof(T)))) {
    throw std::runtime_error("Truncated MNIST trace tensor");
  }
  return values;
}

// Load all weights and input traces before entering the gem5 measurement ROI.
Workload read_workload(const std::string& path) {
  std::ifstream file(path, std::ios::binary);
  if (!file) throw std::runtime_error("Cannot open MNIST trace: " + path);
  std::array<char, 8> magic{};
  if (!file.read(magic.data(), magic.size())) {
    throw std::runtime_error("Cannot read MNIST trace magic");
  }
  const bool stored_input_major = std::memcmp(magic.data(), "SNNMNST2", 8) == 0;
  if (!stored_input_major && std::memcmp(magic.data(), "SNNMNST1", 8) != 0) {
    throw std::runtime_error("Expected SNNMNST1 or SNNMNST2 trace");
  }
  const auto n = read_scalar<std::uint32_t>(file);
  const auto steps = read_scalar<std::uint32_t>(file);
  const auto inputs = read_scalar<std::uint32_t>(file);
  const auto hidden = read_scalar<std::uint32_t>(file);
  const auto outputs = read_scalar<std::uint32_t>(file);
  const auto beta = read_scalar<float>(file);
  const auto threshold = read_scalar<float>(file);
  if (n == 0 || n > 10000 || steps == 0 || steps > 1024 || inputs != 784 ||
      hidden == 0 || hidden > 8192 || outputs != 10) {
    throw std::runtime_error("Invalid MNIST trace dimensions");
  }

  Workload workload;
  workload.steps = steps;
  workload.stored_input_major = stored_input_major;
  workload.first = snn::Layer{inputs, hidden,
      read_tensor<float>(file, std::size_t(inputs) * hidden),
      read_tensor<float>(file, hidden), beta, threshold};
  workload.second = snn::Layer{hidden, outputs,
      read_tensor<float>(file, std::size_t(hidden) * outputs),
      read_tensor<float>(file, outputs), beta, threshold};
  workload.first.validate();
  workload.second.validate();

  for (std::uint32_t image = 0; image < n; ++image) {
    Sample sample;
    sample.label = read_scalar<std::uint8_t>(file);
    sample.expected_prediction = read_scalar<std::uint8_t>(file);
    if (sample.label >= outputs || sample.expected_prediction >= outputs) {
      throw std::runtime_error("Invalid MNIST target/prediction");
    }
    const auto bits = read_tensor<std::uint8_t>(file, std::size_t(steps) * inputs);
    sample.expected_hidden = read_tensor<std::uint8_t>(file, std::size_t(steps) * hidden);
    sample.expected_output = read_tensor<std::uint8_t>(file, std::size_t(steps) * outputs);
    sample.inputs_by_time.resize(steps, std::vector<float>(inputs));
    for (std::uint32_t t = 0; t < steps; ++t) {
      for (std::uint32_t j = 0; j < inputs; ++j) {
        const std::uint8_t bit = bits[std::size_t(t) * inputs + j];
        if (bit > 1) throw std::runtime_error("Non-binary input spike in trace");
        sample.inputs_by_time[t][j] = static_cast<float>(bit);
      }
    }
    workload.samples.push_back(std::move(sample));
  }
  return workload;
}

// Identify the three matched LMUL2 conventional controls.
bool is_m2_control(const std::string& mode) {
  return mode == "sparse_rvv_fused_m2_acc1" ||
         mode == "sparse_rvv_fused_m2_acc2" ||
         mode == "sparse_rvv_fused_m2_acc4";
}

// Dispatch one layer to an existing kernel, without changing trained weights.
std::vector<std::uint8_t> run_layer(
    const std::string& mode, const snn::Layer& layer,
    const std::vector<float>& transposed, const std::vector<float>& spikes,
    snn::State& state) {
  if (is_m2_control(mode)) {
    return snn::step_sparse_rvv_fused_m2(layer, transposed, spikes, state, mode.back() - '0');
  }
  if (mode == "dense") return snn::step(layer, spikes, state, snn::Execution::Dense);
  if (mode == "sparse") return snn::step(layer, spikes, state, snn::Execution::Sparse);
  if (mode == "rvv") return snn::step_rvv(layer, spikes, state);
  if (mode == "sparse_scalar_im") {
    return snn::step_sparse_scalar_input_major(layer, transposed, spikes, state);
  }
  if (mode == "dense_rvv_fused") {
    return snn::step_dense_rvv_fused(layer, transposed, spikes, state);
  }
  if (mode == "sparse_rvv") return snn::step_sparse_rvv(layer, transposed, spikes, state);
  if (mode == "sparse_rvv_fused") {
    return snn::step_sparse_rvv_fused(layer, transposed, spikes, state);
  }
  if (mode == "sparse_rvv_fused_acc2") {
    return snn::step_sparse_rvv_fused_multi(layer, transposed, spikes, state, 2);
  }
  if (mode == "sparse_rvv_fused_acc4") {
    return snn::step_sparse_rvv_fused_multi(layer, transposed, spikes, state, 4);
  }
  throw std::invalid_argument("Unknown inference mode: " + mode);
}

// Exact mode names: sparse_rvv_tile{1,2,4,8}_m{1,2}_{shared,separate}_{reg,mem}.
struct TileMode {
  std::size_t window = 0;
  unsigned lmul = 0;
  bool coalesce = false, resident = false;
};

TileMode tile_mode(const std::string& mode) {
  constexpr char prefix[] = "sparse_rvv_tile";
  constexpr std::size_t p = sizeof(prefix) - 1;
  if (mode.size() <= p + 4 || mode.compare(0, p, prefix) != 0 ||
      mode[p+1] != '_' || mode[p+2] != 'm' || mode[p+4] != '_') return {};
  const char w = mode[p], m = mode[p+3];
  if ((w != '1' && w != '2' && w != '4' && w != '8') ||
      (m != '1' && m != '2')) return {};
  const std::size_t b = static_cast<std::size_t>(w - '0');
  const unsigned l = static_cast<unsigned>(m - '0');
  const auto suffix = mode.substr(p+5);
  if (suffix == "shared_reg") return {b, l, true, true};
  if (suffix == "shared_mem") return {b, l, true, false};
  if (suffix == "separate_reg") return {b, l, false, true};
  if (suffix == "separate_mem") return {b, l, false, false};
  return {};
}

std::size_t temporal_window(const std::string& mode) {
  if (mode == "sparse_rvv_temporal4_weights" || mode == "sparse_rvv_temporal4") return 4;
  return tile_mode(mode).window;
}

bool is_temporal(const std::string& mode) {
  return temporal_window(mode) != 0;
}

// Only the temporal path uses window buffers. Existing non-windowed modes
// retain their original driver and measured allocation behaviour.
std::vector<std::uint8_t> run_window(
    const std::string& mode, const snn::Layer& layer,
    const std::vector<float>& weights, const std::vector<float>* inputs,
    std::size_t steps, snn::State& state) {
  if (mode == "sparse_rvv_temporal4_weights" || mode == "sparse_rvv_temporal4") {
    return snn::step_sparse_rvv_temporal4(layer, weights, inputs, steps,
                                         state, mode == "sparse_rvv_temporal4");
  }
  const auto tile = tile_mode(mode);
  if (tile.window) {
    return snn::step_sparse_rvv_tile(layer, weights, inputs, steps, state,
                                     tile.window, tile.lmul, tile.coalesce, tile.resident);
  }
  // Permit mixed per-layer experiments, preserving timestep order.
  std::vector<std::uint8_t> output(steps * layer.outputs);
  for (std::size_t t = 0; t < steps; ++t) {
    const auto spikes = run_layer(mode, layer, weights, inputs[t], state);
    std::copy(spikes.begin(), spikes.end(), output.begin() + t * layer.outputs);
  }
  return output;
}

// Run complete image inference. Membrane states persist across timesteps and
// reset at the next image. Optional verification compares EVERY emitted spike.
Result infer(const Workload& w, const std::string& first_mode,
             const std::string& second_mode, bool verify) {
  Result result;
  for (const Sample& sample : w.samples) {
    snn::State first_state(w.first.outputs), second_state(w.second.outputs);
    std::vector<std::uint32_t> counts(w.second.outputs, 0);
    std::vector<float> hidden_input(w.first.outputs);
    // For input-major traces, use the loaded weight buffer directly: no
    // transpose and no duplicated weight matrix in memory.
    const auto& first_vector_weights = w.stored_input_major
        ? w.first.weights : w.first_input_major;
    const auto& second_vector_weights = w.stored_input_major
        ? w.second.weights : w.second_input_major;

    const auto first_window = temporal_window(first_mode);
    const auto second_window = temporal_window(second_mode);
    if (first_window && second_window && first_window != second_window) {
      throw std::invalid_argument("Temporal layers must use the same window size");
    }
    if (first_window || second_window) {
      const std::size_t window = std::max(first_window, second_window);
      std::vector<std::vector<float>> hidden_window(
          window, std::vector<float>(w.first.outputs));
      for (std::size_t t = 0; t < w.steps; t += window) {
        const std::size_t len = std::min(window, std::size_t(w.steps) - t);
        // The network is feedforward, so layer 1 may finish a window before
        // layer 2 consumes its real (not oracle) hidden spikes in order.
        const auto hidden = run_window(first_mode, w.first, first_vector_weights,
                                       sample.inputs_by_time.data() + t, len, first_state);
        for (std::size_t k = 0; k < len; ++k) {
          for (std::size_t i = 0; i < w.first.outputs; ++i) {
            const auto bit = hidden[k * w.first.outputs + i];
            result.hidden_spikes += bit;
            if (verify && bit != sample.expected_hidden[(t+k) * w.first.outputs + i]) {
              ++result.hidden_mismatches;
            }
            hidden_window[k][i] = static_cast<float>(bit);
          }
        }
        const auto output = run_window(second_mode, w.second, second_vector_weights,
                                        hidden_window.data(), len, second_state);
        for (std::size_t k = 0; k < len; ++k) {
          for (std::size_t i = 0; i < w.second.outputs; ++i) {
            const auto bit = output[k * w.second.outputs + i];
            result.output_spikes += bit;
            counts[i] += bit;
            if (verify && bit != sample.expected_output[(t+k) * w.second.outputs + i]) {
              ++result.output_mismatches;
            }
          }
        }
      }
    } else for (std::uint32_t t = 0; t < w.steps; ++t) {
      const auto hidden = run_layer(first_mode, w.first, first_vector_weights,
                                    sample.inputs_by_time[t], first_state);
      for (std::size_t i = 0; i < hidden.size(); ++i) {
        result.hidden_spikes += hidden[i];
        if (verify && hidden[i] != sample.expected_hidden[t * hidden.size() + i]) {
          ++result.hidden_mismatches;
        }
        hidden_input[i] = static_cast<float>(hidden[i]);
      }
      const auto output = run_layer(second_mode, w.second, second_vector_weights,
                                    hidden_input, second_state);
      for (std::size_t i = 0; i < output.size(); ++i) {
        result.output_spikes += output[i];
        counts[i] += output[i];
        if (verify && output[i] != sample.expected_output[t * output.size() + i]) {
          ++result.output_mismatches;
        }
      }
    }

    const auto prediction = static_cast<std::uint8_t>(
        std::distance(counts.begin(), std::max_element(counts.begin(), counts.end())));
    if (prediction == sample.label) ++result.correct_predictions;
    if (verify && prediction != sample.expected_prediction) {
      ++result.prediction_mismatches;
    }
  }
  return result;
}

// Restrict benchmark modes explicitly to avoid accidental scalar fallback.
void validate_mode(const std::string& mode) {
  if (mode != "dense" && mode != "sparse" && mode != "rvv" &&
      mode != "sparse_scalar_im" && mode != "dense_rvv_fused" &&
      mode != "sparse_rvv" && mode != "sparse_rvv_fused" &&
      mode != "sparse_rvv_fused_acc2" && mode != "sparse_rvv_fused_acc4" && !is_m2_control(mode) && !is_temporal(mode)) {
    throw std::invalid_argument("Unsupported mode: " + mode);
  }
  if (mode != "dense" && mode != "sparse" &&
      mode != "sparse_scalar_im" && !snn::rvv_available()) {
    throw std::runtime_error("Selected kernel requires a RISC-V RVV build");
  }
}

}  // namespace

// Verify outside the ROI, then measure end-to-end inference with both layers.
int main(int argc, char** argv) {
  try {
    std::string trace, first_mode = "sparse_rvv_fused", second_mode = "sparse_rvv_fused";
    for (int i = 1; i < argc; ++i) {
      if (i + 1 >= argc) throw std::invalid_argument("Missing option value");
      const std::string key = argv[i++];
      const std::string value = argv[i];
      if (key == "--trace") trace = value;
      else if (key == "--mode") first_mode = second_mode = value;
      else if (key == "--first-mode") first_mode = value;
      else if (key == "--second-mode") second_mode = value;
      else throw std::invalid_argument("Unknown option: " + key);
    }
    if (trace.empty()) throw std::invalid_argument("Usage: snn_mnist --trace FILE [--mode MODE]");
    validate_mode(first_mode);
    validate_mode(second_mode);
    Workload work = read_workload(trace);
    // SNNMNST2 stores weights in input-major order. Legacy scalar/dense
    // kernels expect output-major and are deliberately disallowed here.
    if (work.stored_input_major) {
      const auto supports_input_major = [](const std::string& mode) {
        return mode == "sparse_scalar_im" || mode == "dense_rvv_fused" ||
               mode == "sparse_rvv" || mode == "sparse_rvv_fused" ||
               mode == "sparse_rvv_fused_acc2" ||
               mode == "sparse_rvv_fused_acc4" || is_m2_control(mode) || is_temporal(mode);
      };
      if (!supports_input_major(first_mode) || !supports_input_major(second_mode)) {
        throw std::invalid_argument(
            "Input-major traces require a sparse RVV kernel; use SNNMNST1 for scalar/dense");
      }
    }

    // Transpose once per model load. Future measurements must account for
    // preparation costs if weights are frequently swapped or loaded anew.
    if (!work.stored_input_major &&
        (first_mode == "sparse_scalar_im" || first_mode == "dense_rvv_fused" ||
         first_mode == "sparse_rvv" || first_mode == "sparse_rvv_fused" ||
         first_mode == "sparse_rvv_fused_acc2" ||
         first_mode == "sparse_rvv_fused_acc4" || is_m2_control(first_mode) || is_temporal(first_mode))) {
      work.first_input_major = snn::prepare_input_major_weights(work.first);
    }
    if (!work.stored_input_major &&
        (second_mode == "sparse_scalar_im" || second_mode == "dense_rvv_fused" ||
         second_mode == "sparse_rvv" || second_mode == "sparse_rvv_fused" ||
         second_mode == "sparse_rvv_fused_acc2" ||
         second_mode == "sparse_rvv_fused_acc4" || is_m2_control(second_mode) || is_temporal(second_mode))) {
      work.second_input_major = snn::prepare_input_major_weights(work.second);
    }

    const Result checked = infer(work, first_mode, second_mode, true);
    std::cout << "reference_check="
              << (checked.hidden_mismatches == 0 && checked.output_mismatches == 0 &&
                  checked.prediction_mismatches == 0 ? "PASS" : "FAIL")
              << " hidden_spike_mismatches=" << checked.hidden_mismatches
              << " output_spike_mismatches=" << checked.output_mismatches
              << " prediction_mismatches=" << checked.prediction_mismatches << '\n';
    if (checked.hidden_mismatches || checked.output_mismatches || checked.prediction_mismatches) {
      return 3;
    }

#ifdef SNN_GEM5
    m5_reset_stats(0, 0);
#endif
    const Result measured = infer(work, first_mode, second_mode, false);
#ifdef SNN_GEM5
    m5_dump_stats(0, 0);
#endif

    std::cout << "weight_layout=" <<
        (work.stored_input_major ? "pretransposed_input_major" : "original_output_major")
              << " first_mode=" << first_mode << " second_mode=" << second_mode
              << " samples=" << work.samples.size() << " timesteps=" << work.steps
              << " images_correct=" << measured.correct_predictions
              << " accuracy_on_subset=" << std::fixed << std::setprecision(6)
              << static_cast<double>(measured.correct_predictions) / work.samples.size()
              << " hidden_spike_checksum=" << measured.hidden_spikes
              << " output_spike_checksum=" << measured.output_spikes << '\n';
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "SNN MNIST ERROR: " << error.what() << '\n';
    return 2;
  }
}
