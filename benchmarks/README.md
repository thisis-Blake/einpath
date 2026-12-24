# Reproducing the `einpath` Benchmarks

This directory contains the scripts I used to produce every benchmark table in [README.md](../README.md). All three scripts run on a single CPU thread (`OMP_NUM_THREADS=1`), verify 100% of produced contraction trees via independent Python big-integer arithmetic and `cotengra.ContractionTree`, and compute 10,000-resample paired bootstrap confidence intervals.

## Requirements

Install `einpath` along with `opt_einsum` and `cotengra` (plus `kahypar` if you want `cotengra`'s full KaHyPar portfolio):

```bash
pip install -e ".[cotengra]"
```

## 1. Fresh-50 Unseen Validation Suite (Zero External Downloads)

Generates all 50 networks deterministically with seed `20261224` across five families (small random, medium regular, 2D/3D lattices & brickwall circuits, heterogeneous ML/Tucker/Transformer networks, and sparse hypergraphs):

```bash
python benchmarks/bench_fresh50.py --output fresh50_results.json
```

## 2. Google Sycamore-53 (`m = 10, 12, 14, 16, 18, 20`)

Uses the public 53-qubit `pABCDCDAB` Cirq circuit file (`circuit_n53_m20_s0_e0_pABCDCDAB.py`, SHA-256 `560a0bfb071a7299f69d220e3a28f29f6a98480d91bcd1fc0cb7d99e78866359`). Pass `--download` to fetch it automatically into `--data-dir`, or point `--circuit-file` at a local copy:

```bash
python benchmarks/bench_sycamore53.py \
    --data-dir ./benchmark_data \
    --download \
    --output sycamore53_results.json
```

This evaluates unsliced contractions across `einpath`, the 24-feature CMA-ES linear control, `opt_einsum`, and `cotengra`, plus `2^28` GPU memory-constrained slicing via `cotengra.SliceFinder` and interleaved `slice_and_reconfigure`.

## 3. PACE 2017 Treewidth (`n=26`) & `#SAT` / Model Counting (`n=24`)

Expects a dataset directory containing `dataset_manifest.json`, `pace2017/selected/*.gr.xz` (from the [PACE 2017 Treewidth repository](https://github.com/PACE-challenge/Treewidth-PACE-2017-instances)), and `sharpsat_mcc/diverse24/*.cnf[.xz]` (from the [Tractables CNFs repository](https://github.com/Tractables/cnfs)):

```bash
python benchmarks/bench_pace_sharpsat.py \
    --data-dir ./benchmark_data \
    --output pace_sharpsat_results.json
```

Since v0.2 this script also runs the opt-in `variant="unified"` and `variant="linear30"` rules with `cotengra` `k=8` (`unified_1shot_k8`, `linear30_1shot_k8`) and compares each against `MinFill` + `k=8`. That produces the v0.2 row of the PACE 2017 / `#SAT` table in the main README.

In addition to exact big-integer FLOP/memory checks and `cotengra.ContractionTree` parity, every tree on PACE 2017 and `#SAT` is audited against all three tree-decomposition axioms (vertex coverage, edge/clause containment, and running intersection), and all 13 exact PACE 2017 instances are checked against their certified optimal treewidth lower bound.
