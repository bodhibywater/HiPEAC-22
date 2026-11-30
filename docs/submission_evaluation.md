# Final submission evidence (112 runs)

The original temporal study is archived at `results/temporal_study`; supplementary runs were uploaded in commit `2e96ce0` under `results/submission_controls`. All five original sets and three supplementary sets were checked from their archived summaries. The supplementary 16/64 sets use revision `d1b606583ad82a2bf557abc0602a01dfcb4da9fd`, the same binary SHA256, the original exact trace hashes, and the same gem5 executable and model fingerprint as the original study. The 64-image headline cycle and instruction counts and correctness were spot-checked against the raw first ROI and run logs.

## Matched conventional controls

| Kernel | 16 images, cycles | 64 images, cycles |
|---|---:|---:|
| LMUL1 ACC1 | 6,897,680 | 27,975,439 |
| LMUL1 ACC2 | 6,704,467 | 27,118,694 |
| LMUL1 ACC4 | 6,481,079 | 26,250,296 |
| LMUL2 ACC1 | 5,430,722 | 21,954,405 |
| LMUL2 ACC2 | 5,219,678 | 21,076,065 |
| LMUL2 ACC4 | 5,376,442 | 21,764,308 |
| W4 LMUL2 shared/reg | 2,626,151 | not rerun |
| W8 LMUL2 shared/reg | 2,551,782 | 10,157,471 |

The W8 tile achieves 2.0455× and 2.0749× vs LMUL2 ACC2. The original B executable is separately analysed in [temporal_evaluation.md](temporal_evaluation.md); the revised paper deliberately keeps its factorial normalisation unchanged and does not combine cycles across binaries. The legacy summary speedup columns still use only LMUL1 ACC1/2/4.

## Matched 64-image counters

| Counter | LMUL2 ACC2 | W8 shared/reg |
|---|---:|---:|
| Instructions | 37,025,797 | 21,879,444 |
| L1D accesses | 14,509,896 | 5,259,999 |
| L1D misses | 5,705,873 | 983,581 |
| L2 accesses | 3,745,276 | 798,716 |
| L2 misses | 25,189 | 34,151 |
| Branch mispredictions | 303,103 | 312,633 |
| LSQ full events | 369,455 | 8,417 |

The winner saves 51.81% of cycles, 40.91% of instructions, 82.76% of L1D misses and 97.72% of LSQ full events. L2 misses increase 35.58%; absolute branch mispredictions increase 3.14%. Counts are not a causal cycle breakdown.

## Fixed-density recurrence microbenchmark

The separate synthetic executable uses a single 784×256 layer, deterministic binary-fraction FP32 weights, eight 16-timestep sequences, eight-step windows, exactly 98 active inputs per timestep (12.5%). Each window has disjoint, random fixed-size, or repeated active sets. All three modes use LMUL2; separate/shared use the same resident state schedule. The reference is conventional ACC1. All measured spikes and final state match the corresponding reference. The synthetic results are not MNIST accuracy or end-to-end network timings.

| Pattern | Events | Unique rows | Ideal load reduction | ACC1 cycles | Separate cycles | Shared cycles |
|---|---:|---:|---:|---:|---:|---:|
| Disjoint | 12544 | 12544 | 0% | 4069766 | 5015114 | 6416990 |
| Random | 12544 | 8119 | 35.28% | 3929379 | 4115649 | 5127223 |
| Repeated | 12544 | 1568 | 87.5% | 2311882 | 1906819 | 1121541 |

The shared kernel loses to both controls at low/intermediate recurrence but wins at high recurrence. A universal break-even threshold is not established; the activity patterns change cache locality and branch behaviour as well as recurrence.

## Static assembly evidence and limits

The original archived symbol `assembly/B_64_001.txt` includes both paths of `step_sparse_rvv_temporal4`. In the resident path, the weight loop uses vector current accumulators and the LIF path has two state/bias loads and one state store (addresses 16062/16066 and 1617a). The memory-backed path has eight state/bias loads and four state stores. Neither path contains an explicit whole-register vector load/store spill instruction or vector memory instruction with a direct sp base. The resident path carries membrane state in a register across the chronological LIF chain. This establishes that the intended state access reduction survives compilation, not why A2 is slower.

The extracted four-step LMUL2 shared/resident and shared/mem functions (`B_64_003.txt`, `B_64_004.txt`) each have 13 static vsetvli instructions; resident has three vle32.v sites (one weight, two state/bias) and one vse32.v site, memory-backed has nine and four respectively. No explicit whole-register spill/reload instructions or direct vector accesses to sp appear. Static site counts are not dynamic execution counts, and this check cannot exclude spills via computed addresses or other functions. The extracted symbol index does not isolate the shared eight-step kernel; do not assert its saturation is caused by spills.

## Correctness and scope

103 network runs (88 original + 15 supplementary) report exact hidden/output spike and prediction parity against the PyTorch trace, and nine synthetic runs compare spikes and final membrane state with the conventional reference. The 112 runs are configuration evaluations, not independent trials. One trained network and one simulated architecture remain limitations. The paper does not claim silicon speed, energy or area, or universal benefit.

The repository has no top-level license at this audit. A public repository is not automatically an open-source license; choose a license with all contributors' agreement rather than assigning one unilaterally.
