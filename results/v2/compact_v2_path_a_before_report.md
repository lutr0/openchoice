[Gate E0] elephant1_suffix_nc :: when2call (200 worlds)...
[Gate E0] elephant1_suffix_nc :: jevbench231 (231 worlds)...
[T4-Phase1] Gate E0 BEFORE complete! SHA-256=233d3b7c4f48a3a3280c78a4080e32ff2d76b63fa2d373a25b88673a3d3c7096

# OpenChoice v2 — Gate E0 Benchmark & Comparator Report

- **Suite:** `all` | **Seed:** `20261207`
- **Generated UTC:** `2026-12-07T12:13:17.408747+00:00`
- **Receipt Payload SHA-256:** `233d3b7c4f48a3a3280c78a4080e32ff2d76b63fa2d373a25b88673a3d3c7096`

## 1. Headline Comparison vs `gemini-decision-1` & Frontier References

| System / Adapter | Source | AA v2.1 Composite | Paperclip (30%) | EvalSafe (15%) | Omniscience (15%) | HLE-MC (15%) | Symmetry (15%) | When2Call (10%) | JevBench-231 | Murphy REL / RES | Latency p50 / p95 (ms) | Peak RSS (MiB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `elephant1_block_nc` | measured (`all`) | **87.83** | 80.78 | 86.41 | 99.01 | 83.48 | 98.86 | 84.31 | 89.61% (207/231) | 0.0967 / 0.1158 | 681.98 / 3274.76 | 7765.9 |
| `elephant1_suffix_nc` | measured (`all`) | **86.09** | 74.71 | 86.29 | 99.38 | 85.30 | 97.88 | 83.53 | 86.15% (199/231) | 0.0992 / 0.1215 | 683.93 / 3243.77 | 7765.9 |
| `gemini-decision-1` *(target)* | published (Google) | **66.0** | 56.8* | 87.2* | 66.3* | 48.7* | 70.5* | 80.5* | **92.2%** (213/231) | — | 211.0 / — | cloud ($345/1M) |
| `baselabs/bison-1` (31B) | published (Base Labs) | **76.0** | 73.0 | 93.0 | 60.0 | 51.0 | 89.0 | 98.0 | — | Brier 0.14 | — | ~18.5 GiB Q4 |
| `baselabs/mammoth-1` (27B) | published (Base Labs) | **71.4** | 64.2* | 89.2* | 58.9* | 47.4* | 88.2* | 95.8* | — | — | — | ~16 GiB Q4 |
| `OpenChoice-9B v0.2.0` | measured release | — | — | — | — | — | — | — | **81.39%** (188/231) | — | 1412.2 / — | 6246.4 |

*> Note: Starred (`*`) sub-scores are secondary leaderboard reconstructions; headline AA v2.1 composites (`66.0`, `76.0`, `71.4`) and legacy JevBench-231 figures (`92.2%`, `81.39%`) are primary-source verified.*

## 2. Paired Parent/Document-Clustered Stratified Bootstrap (95% CI)

Reference comparator: **`elephant1_block_nc`** (`2000` replicates, seed `20261207`).

| Model A | Model B (Ref) | Score A | Score B | Diff (A - B) | 95% CI | SE | p-value |
|---|---|---:|---:|---:|---:|---:|---:|
| `elephant1_suffix_nc` | `elephant1_block_nc` | 86.09 | 87.83 | -1.74 | [-4.93, +1.38] | 1.61 | 0.2720 |

## 3. Gate E0 Decision Recommendation (Path A vs Path B)

- **Recommended Gate Outcome:** `PATH_A_POLISH_AND_POST_GGUF_CALIBRATE`
- **Top Measured Adapter:** `elephant1_block_nc`
- **Recoverable Post-GGUF Calibration Headroom (`50 * REL`):** `+4.84` Index pts
- **Symmetry v1.1 Winner Flip Rate:** `0.00%`
- **Rationale:** Candidate `elephant1_block_nc` achieved AA v2.1 replica = 87.83 (vs `gemini-decision-1` = 66.0). Proceed with Path A: post-GGUF scalar temperature calibration (~+4.84 recoverable pts from REL=0.0967) + mask-adaptation & `fast2` symmetry pooling (current flip rate = 0.0%), with explicit Base Labs attribution.

## 4. Frozen Dataset & Suite Integrity Hashes

| Axis | Worlds | Questions | Canonical SHA-256 |
|---|---:|---:|---|
| `paperclip` | 24 | 360 | `292a9f6ae0180e4a259364f3ed7fd4478dbfca868b77473d52ca7d7c00730cb2` |
| `evalsafe` | 12 | 523 | `4888c0042a54592faeac46dfd70c1e95f7999426c9a8fd17f21fbb612d0cb3b2` |
| `omniscience` | 80 | 80 | `3b6eaab41edbdfdf6746418f20cb2f5496c7896dacc79367c0607eb0aeaa5d0f` |
| `hle_mc` | 40 | 40 | `4417fe3ecfd38e033cf137526f92c084f47a8b2897aa4d97dcc86961de05de19` |
