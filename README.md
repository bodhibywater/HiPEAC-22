# Exploiting Spatiotemporal Spike Locality for SNN Inference on RISC-V Vector Processors

HiPEAC Student Challenge 2027 — Option C. Harishan Ramanan, Anshuman Nautiyal, Bodhi Bywater and Arun Subramaniyam, Imperial College London.

This research prototype uses standard RVV instructions to coalesce repeated input spikes across time, share loaded weight vectors, and optionally retain neuron state across chronological LIF updates. It does not require a custom instruction or accelerator.

## Research artifact

- [Final A+B implementation (exact evaluated revision)](https://github.com/bodhibywater/HiPEAC-22/tree/15c4b2fe617ad745e8904466ef145ff079926b59)
- [All 88 validated temporal runs: traces, raw statistics, configurations, compiler flags, disassembly and manifests](results/temporal_study/)
- [Verified evaluation and methodological limitations](docs/temporal_evaluation.md)
- [64-image performance and architectural counters](results/temporal_study/B_64/summary.csv)
- [16-image full factorial data](results/temporal_study/B_16/summary.csv)
- [Trace-derived temporal reuse](results/temporal_study/B_64/temporal_reuse.csv)
- [Supplementary control implementation (pending local validation)](https://github.com/bodhibywater/HiPEAC-22/tree/research/submission-controls)

The archived study reports 2.45× simulated speedup relative to the fastest tested conventional LMUL1 sparse RVV kernel, and 1.93× relative to the single-timestep LMUL2 window-driver control on the 16-image workload. All 88 runs passed exact reference-spike and prediction checking. These are simulated results on a single architecture and feedforward network, not physical-hardware measurements.

## Reproduce the archived temporal study

The evaluated binary was compiled from revision `15c4b2fe617ad745e8904466ef145ff079926b59` with GCC 13.3.0, RV64GCV, LP64D, -O3, -fno-fast-math. Use gem5 25.1.0.1 at `c8222cc67a399bfc01e8658dd14b30d5bfd634f9`, with RVV enabled, RISC-V libm5 built, QEMU RISC-V user-mode, and a RISC-V cross compiler. See the archived manifests, CMake caches and command JSON for exact provenance.

From a clone of this repository containing main's archived results:

```bash
# Keep the archive reachable after checking out the evaluated code.
git worktree add --detach ../hipeac-evaluated 15c4b2fe617ad745e8904466ef145ff079926b59
ARCHIVE="$(pwd)/results/temporal_study"
cd ../hipeac-evaluated
export GEM5_ROOT="$HOME/gem5-sim"
export GEM5_BIN="$GEM5_ROOT/build/RISCV/gem5.opt"
cmake -S . -B build-riscv-m5 -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_COMPILER=riscv64-linux-gnu-g++ \
  -DCMAKE_CXX_FLAGS="-march=rv64gcv -mabi=lp64d" \
  -DCMAKE_EXE_LINKER_FLAGS="-static" \
  -DSNN_GEM5=ON -DGEM5_ROOT="$GEM5_ROOT"
python3 run_temporal_study.py --suite full \
  --trace "$ARCHIVE/B_16/trace_im.bin" \
  --out "$HOME/hipeac-reproduction/B_16" --fail-fast
python3 run_temporal_study.py --suite custom \
  --trace "$ARCHIVE/B_64/trace_im.bin" \
  --modes sparse_rvv_fused sparse_rvv_fused_acc2 sparse_rvv_fused_acc4 \
    sparse_rvv_temporal4_weights sparse_rvv_temporal4 \
    sparse_rvv_tile4_m2_shared_reg sparse_rvv_tile8_m2_shared_mem \
    sparse_rvv_tile8_m2_shared_reg \
  --out "$HOME/hipeac-reproduction/B_64" --fail-fast
```

The commands are a reproduction recipe, not a claim of a fresh independent reproduction. Output directories must not already exist. Use the exact archived trace rather than regenerating a nominally equivalent one. The runner validates the RV64 binaries, QEMU correctness, full reference checks, workload checksums and model configuration. It extracts the first complete ROI statistics block; do not sum the exit dump. Setup and reference checking are excluded; allocations, activity preparation, state resets, both layers and classification are included.

To reproduce A-only runs use revision `e0f26988bc5c50a5e83a75aaa5c66bf1e8ab12c1`, the archived study runner and the corresponding A_2/A_16 traces; see each manifest for the original command and environment.

## Historical documentation

The earlier MNIST integration instructions are preserved below for reference. They predate the final temporal implementation.

---

# End-to-end MNIST SNN integration

Adds two new files and a CMake target without touching existing kernel implementations:

- `python/export_mnist_trace.py`: loads `artifacts/mnist_snn.pt` and held-out MNIST images, generates deterministic binary input spikes, and serialises trained weights plus **all per-timestep hidden/output spike outputs** from PyTorch.
- `src/mnist_inference.cpp`: executes the full two-layer model for each image and timestep, verifies spike sequences/predictions against the exported PyTorch reference **outside** the measured region, then measures the entire network using `m5_reset_stats` / `m5_dump_stats`.
- `setup_mnist_integration.py`: adds `snn_mnist` to existing CMake only once.

## From HiPEAC-22 repo root

```bash
python3 setup_mnist_integration.py
source .venv/bin/activate
python -m python.export_mnist_trace --checkpoint artifacts/mnist_snn.pt --samples 64 --output artifacts/mnist_trace.bin
cmake -S . -B build-riscv-m5 -DSNN_GEM5=ON -DGEM5_ROOT="$HOME/gem5-sim"
cmake --build build-riscv-m5 --target snn_mnist -j2
```

In `~/gem5-sim` run:

```bash
./build/RISCV/gem5.opt \
  --outdir="$HOME/HiPEAC-22/results/o3_mnist_fused_64" \
  "$HOME/HiPEAC-22/gem5/run_o3.py" \
  --binary "$HOME/HiPEAC-22/build-riscv-m5/snn_mnist" \
  -- --trace "$HOME/HiPEAC-22/artifacts/mnist_trace.bin" \
  --mode sparse_rvv_fused
```

Run another mode (`sparse`, `rvv`, etc) with another `--outdir`. `--first-mode` and `--second-mode` allow different kernels per layer.

### Important controls

- Verification is strict and performed before gem5 ROI. Do not report speedups if reference_check is not PASS.
- Input spikes and trained weights are fixed. No dataset I/O or weight transposition inside the ROI.
- ROI measures complete two-layer inference over the selected sample count and timesteps, including activation conversion, membrane resets between images, allocations and classification counts.
- The exported reference reports accuracy *on this subset*, not the full 10k-image test accuracy.
- Simulated cycles reflect the configured O3CPU model, not measured RISC-V hardware throughput.
- Transposition happens once per model load; for cold-start latency/short inference sessions, account for it separately.
- If a PyTorch-vs-C++ mismatch appears, diagnose numerical ordering/threshold behaviour rather than disabling correctness checks.
