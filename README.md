# Exploiting Spatiotemporal Spike Locality for SNN Inference on RISC-V Vector Processors

HiPEAC Student Challenge 2027 — Option C. Harishan Ramanan, Anshuman Nautiyal, Bodhi Bywater and Arun Subramaniyam, Imperial College London.

This research prototype uses standard RVV instructions to coalesce repeated input spikes across time, share loaded weight vectors, and optionally retain neuron state across chronological LIF updates. It does not require a custom instruction or accelerator.

## Licence and citation

The original project software and associated software documentation are available under the [MIT License](LICENSE). This permission also covers the authors' original software in the linked research branches and archived evaluated source revisions. The evaluated commits themselves remain unchanged for reproducibility.

Third-party components and materials retain their applicable terms. In particular, the MNIST-derived artifacts, external simulator/toolchain software, and third-party code appearing in generated disassembly are not relicensed by this notice. The MIT grant is not a blanket licence for the paper or all archived data.

Please use [CITATION.cff](CITATION.cff) to cite this software artifact. GitHub exposes the citation metadata through its citation feature. The metadata identifies the research software, not an accepted or published conference paper.

## Research artifact

- [Final A+B implementation (exact evaluated revision)](https://github.com/bodhibywater/HiPEAC-22/tree/15c4b2fe617ad745e8904466ef145ff079926b59)
- [All 88 validated temporal runs: traces, raw statistics, configurations, compiler flags, disassembly and manifests](results/temporal_study/)
- [Verified evaluation and methodological limitations](docs/temporal_evaluation.md)
- [64-image performance and architectural counters](results/temporal_study/B_64/summary.csv)
- [16-image full factorial data](results/temporal_study/B_16/summary.csv)
- [Trace-derived temporal reuse](results/temporal_study/B_64/temporal_reuse.csv)
- [Supplementary control implementation (evaluated revision d1b6065)](https://github.com/bodhibywater/HiPEAC-22/tree/d1b606583ad82a2bf557abc0602a01dfcb4da9fd)
- [24 supplementary runs, including the matched-LMUL controls and fixed-density recurrence microbenchmark](results/submission_controls/)
- [Final audit and assembly findings](docs/submission_evaluation.md)
- [Matched 64-image results](results/submission_controls/Controls_64/summary.csv) · [Matched 16-image results](results/submission_controls/Controls_16/summary.csv) · [Synthetic recurrence](results/submission_controls/Recurrence/summary.csv)
- [Regenerate quantitative paper figures from archived CSVs](scripts/reproduce_paper_figures.py)

**Final result:** the eight-step LMUL2 shared/resident tile achieves 2.07× simulated speedup (51.8% fewer cycles) over the fastest of six conventional kernels (LMUL2 ACC2) on the same 64-image trace and executable, and 2.05× on 16 images. The original factorial retains its own LMUL1 ACC4 reference (2.45× on 64 images in the original executable). At fixed 12.5% spike density, the synthetic layer's shared kernel achieves 0.63×, 0.77× and 2.06× versus conventional LMUL2 ACC1 for disjoint, random and repeated activity. All 103 network runs passed exact PyTorch spike/prediction checking; the nine synthetic runs match conventional reference spikes and final state. These are simulated results, not silicon measurements.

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

## Reproduce the matched-LMUL and recurrence follow-up

From the main checkout, keep the exact archived traces reachable and build the supplemental evaluated revision in a separate worktree:

```bash
ARCHIVE="$(pwd)/results/temporal_study"
git worktree add --detach ../hipeac-controls d1b606583ad82a2bf557abc0602a01dfcb4da9fd
cd ../hipeac-controls
export GEM5_ROOT="$HOME/gem5-sim"
export GEM5_BIN="$GEM5_ROOT/build/RISCV/gem5.opt"
cmake -S . -B build-riscv-m5 -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_COMPILER=riscv64-linux-gnu-g++ \
  -DCMAKE_CXX_FLAGS="-march=rv64gcv -mabi=lp64d" \
  -DCMAKE_EXE_LINKER_FLAGS="-static" \
  -DSNN_GEM5=ON -DGEM5_ROOT="$GEM5_ROOT"
BASELINES=(sparse_rvv_fused sparse_rvv_fused_acc2 sparse_rvv_fused_acc4
  sparse_rvv_fused_m2_acc1 sparse_rvv_fused_m2_acc2 sparse_rvv_fused_m2_acc4)
python3 run_temporal_study.py --suite custom --trace "$ARCHIVE/B_16/trace_im.bin" \
  --modes "${BASELINES[@]}" sparse_rvv_tile4_m2_shared_reg sparse_rvv_tile8_m2_shared_reg \
  --out "$HOME/hipeac-reproduction/Controls_16" --fail-fast
python3 run_recurrence_study.py --samples 8 --out "$HOME/hipeac-reproduction/Recurrence"
python3 run_temporal_study.py --suite custom --no-build --trace "$ARCHIVE/B_64/trace_im.bin" \
  --modes "${BASELINES[@]}" sparse_rvv_tile8_m2_shared_reg \
  --out "$HOME/hipeac-reproduction/Controls_64" --fail-fast
```

The original runner's `speedup_vs_best_sparse` field retains its historical LMUL1 definition. For the final matched comparisons, compute the minimum cycles across all six passing conventional kernels within the same suite. Do not mix binary revisions. Use the archived summary and raw logs for the paper; the synthetic benchmark is a separate layer experiment, not a classification test.

From the main checkout, with numpy, pandas and matplotlib installed, run:

```bash
python3 scripts/reproduce_paper_figures.py --out paper_figures
```

This regenerates the five quantitative plots from raw archived summary tables. The paper's conceptual dataflow illustration is not derived from measured data.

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
