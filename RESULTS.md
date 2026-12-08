# OpenChoice Results

**Runtime, quantization, and benchmark-version labels matter.** OpenChoice v2 measurements below are separated strictly by quantization (`Q4_K_M` GGUF vs `Q8_0` GGUF vs `LLM.int8` PyTorch), attention mask (`auto_nc` / `block_nc` / `suffix_nc` / `causal`), symmetry mode (`fast2` vs `none`), and benchmark suite (frozen legacy `JevBench-231` `bb05a33` vs published official Artificial Analysis `v2.1` vs internal 6-axis AA-proxy replica). Comparator scores marked “published” are primary-source author-reported figures, not local reruns. No affiliation with Google, TypeSafe, or Base Labs is claimed.

---

## OpenChoice v2 results

All OpenChoice v2 experiments were run on local CPU and Google Colab Compute Units only (`$0.00` GCP cash spend). Raw benchmark input text is omitted from all published ledgers in `results/v2/`.

### 1. Frozen Legacy `JevBench-231` (`bb05a33`, 231 public v1.2 items)

Canonical frozen suite SHA-256: `d8b87702e5b9b6a591219827a559739ecfe2a1e7eb30d00c85c3dc21878b5200` (byte-identical to upstream `fstandhartinger/jevbench@bb05a33`). All measured v2 runs recorded **`0` errors** across all 231 worlds.

| System / Variant | Precision & Runtime | Mask / Symmetry | Accuracy | Correct / 231 | Δ vs `gemini-decision-1` (213) | Δ vs v0.2.0 (188) | Key Calibration / Resource Metrics | Receipt |
|---|---|---|---:|---:|---:|---:|---|---|
| **`OpenChoice v2 Ultra`** (`baselabs/bison-1`, 60L 31B dense) | `Q4_K_M` (`Q8_0` IO, 19.12 GiB GGUF, CUDA T4) | `auto_nc` (`ub=4096`) / **`fast2`** | **95.24%** | **220 / 231** | **+7 (+3.03 pp)** | **+32 (+13.85 pp)** | Wilson 95% CI `[91.68%, 97.32%]`; Decision Score `96.08`, Sel. Brier `0.0308`, Multi Brier `0.0747`, ECE `0.0444`, `rel_binned 0.0107` | [summary](results/v2/bison1_q4_auto_nc_merged_231_summary.json), [ledger](results/v2/bison1_q4_auto_nc_231_merged_ledger.jsonl) |
| **`OpenChoice v2 Ultra`** (`baselabs/bison-1`, 60L 31B dense) | `Q4_K_M` (`Q8_0` IO, 19.12 GiB GGUF, CUDA T4) | `auto_nc` (`ub=4096`) / **`none`** | **94.37%** | **218 / 231** | **+5 (+2.16 pp)** | **+30 (+12.99 pp)** | Wilson 95% CI `[90.61%, 96.68%]`; Decision Score `95.70`, Sel. Brier **`0.0298`**, Multi Brier `0.0747`, ECE **`0.0362`**, `rel_binned 0.0064` | [summary](results/v2/bison1_q4_auto_nc_merged_231_summary.json), [ledger](results/v2/bison1_q4_auto_nc_231_merged_ledger.jsonl) |
| `gemini-decision-1` *(target)* | Hosted Cloud API ($345/1M) | Cloud | **92.21%** | 213 / 231 | `0` | +25 | Published (Google launch chart, attributed to legacy 231 public items) | Published primary |
| **`OpenChoice v2 Pro`** (`baselabs/groundhog-1`, 30L 26B-A4B MoE) | `Q8_0` GGUF (CUDA T4) | `auto_nc` (`ub=8192`) / `fast2` | **91.34%** | 211 / 231 | -2 (-0.87 pp) | +23 | 12/18 families at 100%; live `--cpu-moe vram4g` probe `4,075 MiB` (`3.98 GiB`) | [replay](results/v2/groundhog1_q8_cuda_auto_nc_replay.json), [VRAM proof](results/v2/groundhog1_q8_vram4g_proof.json) |
| **`OpenChoice v2 Pro`** (`baselabs/groundhog-1`, 30L 26B-A4B MoE) | `Q8_0` GGUF (CUDA T4) | `auto_nc` (`ub=8192`) / `none` | **90.91%** | 210 / 231 | -3 (-1.30 pp) | +22 | `0` errors | [replay](results/v2/groundhog1_q8_cuda_auto_nc_replay.json) |
| **`OpenChoice v2 Pro`** (local CPU) | `Q4_K_M` GGUF (`16.54 GiB`, CPU) | `suffix_nc` / `none` | **90.48%** | 209 / 231 | -4 (-1.73 pp) | +21 | `19.3 GiB` peak RSS (`19,735 MiB`), est. `--cpu-moe vram4g` `2,385 MiB` (`2.33 GiB`) | [receipt](results/v2/groundhog1_q4_cpu_jevbench231_receipt.json) |
| **`OpenChoice v2 Compact`** (`elephant-1` + Path A LoRA) | LLM.int8 FP16 (PyTorch T4) | `block_nc` / `none` | **90.04%** | 208 / 231 | -5 (-2.16 pp) | +20 | `7.70 GiB` peak RSS | [receipt](results/v2/compact_v2_path_a_block_nc_receipt.json) |
| `baselabs/elephant-1` *(stock 9B)* | LLM.int8 FP16 (PyTorch T4) | `block_nc` / `none` | **89.61%** | 207 / 231 | -6 (-2.60 pp) | +19 | `7.58 GiB` peak RSS | [report](results/v2/compact_v2_path_a_before_report.md) |
| **`OpenChoice v2 Compact`** (local CPU) | `Q4_K_M` GGUF (`5.99 GiB`, `T=1.0`, CPU) | `suffix_nc` / `fast2` | **87.45%** | 202 / 231 | -11 (-4.76 pp) | +14 | `7.49 GiB` peak RSS (`7,668 MiB`); beats hosted `jev-1.13.0` (+2) | [receipt](results/v2/compact_v2_q4_cpu_jevbench231_receipt.json) |
| `jev-1.13.0` *(TypeSafe hosted)* | Hosted Cloud API | Cloud | **86.58%** | 200 / 231 | -13 | +12 | Published (TypeSafe) | Published primary |
| **`Qwen4-35B-A3B`** *(zero-shot base, local CPU)* | `Q4_K_M` 3-shard GGUF (`30.63 GiB`, CPU) | `causal` / `none` | **86.15%** | 199 / 231 | -14 (-6.06 pp) | +11 | `22.9 GiB` peak RSS (`23,453 MiB`); `long_policy 15/19`; live `--cpu-moe vram4g` text `3,863 MiB` (`3.77 GiB`) | [receipt](results/v2/qwen4_35b_q4_cpu_jevbench231_receipt.json), [VRAM proof](results/v2/qwen4_35b_q4_cuda_vram4g_proof.json) |
| `OpenChoice-9B v0.2.0` *(prior local)* | `Q4_K_M` GGUF (`5.24 GiB`, CPU) | `causal` / `none` | **81.39%** | 188 / 231 | -25 | `0` | Prior release | [receipt](results/gguf-jevbench.json) |

**`OpenChoice v2 Ultra` (`bison-1 Q4_K_M`) Reproducibility & Error Profile:**
- **Exact artifact hashes (bit-for-bit identical across 3 independent Colab `T4 High-RAM` runs):**
  - GGUF SHA-256: `eb621a74684f1348558c10e8c4075c4acf06a41b0fc31ac5c19ed865ebd2f6f3` (`gemma4.attention.non_causal_dense=true`, `gemma4.decision.type=slot`, `Q8_0` `token_embd` & `output`)
  - Tensor data SHA-256: `398fffaee1a6e6cebb69fef1171a43b7c2bd31be1909543a17efaeac1bd70a39`
  - Merged 231-world ledger SHA-256: `ce304a2b71d7ac41bb70a9db3e1108426ba47b56d89451de577e69811d6a2165`
- **By Primitive (`fast2` / `none`):** Choice `132/139 (95.0%)` / `131/139 (94.2%)`, Noul `72/74 (97.3%)` / `71/74 (95.9%)`, Score `16/18 (88.9%)` / `16/18 (88.9%)`.
- **By Family (`fast2`):** 15 of 18 families at `100.0%` (`adequacy 12/12`, `adversarial 6/6`, `ambiguous 7/7`, `extraction 24/24`, `fact 12/12`, `intent 24/24`, `judge_hard 17/17`, `ordinal 12/12`, `policy 12/12`, `probability 10/10`, `routing 12/12`, `routing_hard 5/5`, `tool_selection 12/12`, `tradeoff 6/6`, `trap 8/8`). Remaining 11 misses: `temporal_numeric 9/15`, `long_policy 15/19`, `multi_hop 17/18`.
- **Statistical & contamination boundaries:** Single-sample Wilson 95% CIs (`[91.68%, 97.32%]` for `220/231`; `[90.61%, 96.68%]` for `218/231`) overlap `92.21%` (`213/231`), and Google's per-item predictions are unpublished, preventing a paired McNemar test. Base Labs' model cards for `bison-1` (6.71M rows), `groundhog-1` (6.71M rows), and `elephant-1` (6.21M rows) disclose that upstream post-training included *"public benchmark sets"*, so legacy `JevBench-231` cannot be certified unseen upstream. This is not a sealed `JevBench v1.5.1`/`v1.6.1` composite or Benchmark Heaven's Oct 27 1,500-item draw (`gemini-decision-1 = 86.3%`).

### 2. Artificial Analysis Decision Index v2.1 (Official vs Internal Replica)

**Official published AA `v2.1` scores (Table 2A) and our internal 6-axis AA-proxy replica scores (Table 2B) are distinct suites and must not be compared numerically across tables.**

#### Table 2A: Official Published AA Decision Index `v2.1` (Upstream BF16 / Cloud API)

| Upstream Model | Published Official AA v2.1 | Paperclip (30%) | EvalSafe (15%) | Omniscience (15%) | HLE-MC (15%) | Symmetry (15%) | When2Call (10%) | Scope Note |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `baselabs/bison-1` (31B, upstream of Ultra) | **76.0** (+10.0 vs Gemini) | 73.0 | 93.0 | 60.0 | 51.0 | 89.0 | 98.0 | Published official upstream BF16/API (not our `Q4_K_M` GGUF) |
| `baselabs/mammoth-1` (27B) | **71.4** (+5.4 vs Gemini) | 64.2* | 89.2* | 58.9* | 47.4* | 88.2* | 95.8* | Published official composite (`*` secondary sub-score reconstructions) |
| `gemini-decision-1` *(Google)* | **66.0** | 56.8* | 87.2* | 66.3* | 48.7* | 70.5* | 80.5* | Published official composite |

#### Table 2B: Internal 6-Axis Within-Harness AA-Proxy Replica (9B `LLM.int8` 2×2 Matrix)

In this internal diagnostic suite, 60% of composite weight comes from synthetic proxies (`Paperclip`, `Omniscience`, `Symmetry`). It measures within-harness deltas, not official AA leaderboard standing.

| 9B Variant (`LLM.int8 FP16`) | Internal Replica Composite | Paperclip (30%) | EvalSafe (15%) | Omniscience (15%) | HLE-MC (15%) | Symmetry (15%) | When2Call (10%) | JevBench-231 | Receipt |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `stock elephant-1` (`block_nc`) | **87.83** | **80.78** | 86.41 | 99.01 | 83.48 | 98.86 | 84.31 | 89.61% (207/231) | [before report](results/v2/compact_v2_path_a_before_report.md) |
| `stock elephant-1` (`suffix_nc`) | 86.09 | 74.71 | 86.29 | 99.38 | 85.30 | 97.88 | 83.53 | 86.15% (199/231) | [before report](results/v2/compact_v2_path_a_before_report.md) |
| `openchoice_v2_path_a` (`suffix_nc`) | 86.44 | 74.51 | 86.85 | **99.95** | 84.77 | 99.76 | 83.87 | 86.15% (199/231) | [receipt](results/v2/compact_v2_path_a_suffix_nc_receipt.json) |
| `openchoice_v2_path_a` (`block_nc`) | 85.87 | 73.04 | 86.54 | 99.89 | 83.44 | **99.93** | **84.83** | **90.04% (208/231)** | [receipt](results/v2/compact_v2_path_a_block_nc_receipt.json) |

*Disclosed trade-off:* The 60-step full-attention Path A LoRA improved Symmetry (`98.86 -> 99.93`), Omniscience (`99.01 -> 99.89`), When2Call (`84.31 -> 84.83`), and `block_nc` JevBench-231 (`207 -> 208`), while regressing `block_nc` Paperclip (`80.78 -> 73.04`) due to `suffix_nc`-only updates on 18 synthetic documents.

### 3. Live `< 4 GiB` (`4,096 MiB`) Consumer GPU VRAM Proofs

Measured live via `nvidia-smi` on CUDA with `oc_open_v3 --cpu-moe vram4g` (`n_ctx=8192, n_ubatch=512, kv_q8=True`):

| Model & Quantization | On-Disk Size | Live `nvidia-smi` Text Peak (`MiB` / `GiB`) | `< 4.00 GiB` Text? | Notes & GPU Vision Peak | Receipt |
|---|---:|---:|:---:|---|---|
| `Qwen4-35B-A3B Q4_K_M` | `30.63 GiB` | **`3,863 MiB` (`3.77 GiB`)** *(loaded `3,829 MiB`)* | **YES** (`233 MiB` headroom) | GPU `mmproj-Q8_0` brings total to `4,481 MiB` (`4.38 GiB`, `vision_under_4gib: false`); keep projector on CPU for `<= 4 GiB` GPUs. Live CUDA vision counterfactuals passed (`red->red` 6.4s, `blue->blue` 5.4s). | [VRAM proof](results/v2/qwen4_35b_q4_cuda_vram4g_proof.json) |
| `OpenChoice v2 Pro` (`groundhog-1 Q8_0`) | `25.75 GiB` | **`4,075 MiB` (`3.98 GiB`**, `4.27 GB` dec.) | **YES** (`21 MiB` headroom) | Tight margin at `Q8_0`; `Q4_K_M` (`16.54 GiB`) estimated at `2,385 MiB` (`2.33 GiB`). | [VRAM proof](results/v2/groundhog1_q8_vram4g_proof.json) |
| `OpenChoice v2 Ultra` (`bison-1 Q4_K_M`, dense) | `19.12 GiB` | `12,551 MiB` (`12.26 GiB`, `gpu_layers=20`) | **NO** | Dense 31B model targets 24+ GB GPU or 32+ GB CPU RAM, not `< 4 GiB` `--cpu-moe`. | [VRAM proof](results/v2/bison1_q4_t4_vram_proof.json) |

### 4. Multimodal Vision Verification (16/16 Live Counterfactual Proofs)

Live HTTP `POST /v1/systemone` tests ([scripts/verify_vision_e2e.py](scripts/verify_vision_e2e.py)) sending identical text prompts whose correct answer flips strictly on PNG pixels, executed on local CPU against SHA-256-verified frozen `mmproj` projectors:

| Package | Architecture | Projector (`SHA-256` prefix) | Symmetry | Red / Blue / Green / Checkerboard `P(correct)` | Checkerboard Noul `P(true)` | Receipt |
|---|---|---|---|---|---|---|
| `Lutr0/OpenChoice-v2-Ultra-31B-GGUF` | Gemma-4-31B | `mmproj-F16.gguf` (`1.12 GiB`, `6edcca22...`) | `none` | `0.9999` / `0.9999` / `0.9999` / `1.0000` | `0.9955` | [HF serving-smoke.json](https://huggingface.co/Lutr0/OpenChoice-v2-Ultra-31B-GGUF/blob/5844e6fc0fe6eee595910ab3b98dfcc7b5fa380a/serving-smoke.json) |
| `openchoice-v2-pro-groundhog1-Q4_K_M` | Gemma-4-26B-A4B | `mmproj-F16.gguf` (`1.11 GiB`, `418a6d87...`) | `none` | `1.0000` / `0.9999` / `0.9998` / `0.9999` | `0.9826` | [receipt](results/v2/vision_e2e_groundhog1_pro.json) |
| `openchoice-v2-compact-Q4_K_M` | Qwen3.5-9B | `mmproj-F16.gguf` (`876 MiB`, `f70dc350...`) | `fast2` | `1.0000` / `0.9999` / `0.9999` / `0.9999` | `0.9443` | [receipt](results/v2/vision_e2e_compact_v2.json) |
| `qwen4-35b-a3b-Q4_K_M` | Qwen4-35B-A3B | `mmproj-Qwen4-35B-A3B-Q8_0.gguf` (`586 MiB`, `a9a7a9f7...`) | `none` | `1.0000` / `0.9447` / `1.0000` / `1.0000` | `0.9353` | [receipt](results/v2/vision_e2e_qwen4_35b.json) |

*Scope:* These 16/16 counterfactual cases verify end-to-end frozen-`mmproj` multimodal execution, API security guards, and pixel sensitivity across all four packages and model families — they are not broad OCR or `ImageJevBench` accuracy claims. Live local HTTP verification for `openchoice-v2-compact-Q4_K_M` (`0.0` determinism diff, `billing_units=0`, `7.36 GiB` peak RSS) is recorded in [local_server_verify_compact_v2.json](results/v2/local_server_verify_compact_v2.json).

### 5. MMDM (`mmdm-v2`, 5,448 questions, Dec 2026)

Evaluated with `mmdm-eval` against `shenjunhao/mmdm` @ `1551e88c3b5290d6c5d3fb4c01b0ec00c57cfe7e` (`mmdm.jsonl` SHA-256 `70fb1ba6a61406bbb25b3125e63c21f3e1fc2ac0dce5b57525ff1cbc0c61d2ed`, `--context-limit 32768 --service-overhead 1536 --option-cap 255`, `mask_mode=auto_nc`, `symmetry=none`, `kv_q8=false`, `n_ubatch=512`, `gpu_layers=999` on Colab T4 CUDA; includes 2-line upstream compatibility fix in `mmdm_eval/runner.py` for `source` stored as string on `1551e88c`). Published reference rows below come from the official Dec 1, 2026 `mmdm-benchmark.github.io` snapshot (and `mmdm-benchmark/mmdm#2` for `VisionJEV-v0.2-9B`).

| System (MMDM `mmdm-v2`, 5,448 questions) | Format / Size | Coverage | Hard Single (`4,112`) | Hard Set (`633`) | Soft Brier (`703`, ↓) | Score MAE / NMAE (`663`, ↓) | Receipt / Source |
|---|---|---:|---:|---:|---:|---|---|
| **`OpenChoice v2 Compact`** (`4ca0ba74...`, 32K) | **9B `Q4_K_M` (`5.99 GiB`)** | `99.23%` (`5,406/5,448`, `0` HTTP errs, `42` `fixed_fields_exceed_budget`) | **`63.42%`** (`2,608/4,112`; `63.98%` valid) | **`23.70%`** (`150/633`; `23.92%` valid) | `0.2492` (`TV 0.4375`) | `0.8588` / `0.2193` | [summary](results/v2/mmdm_compact_v2_summary.json), [complete](results/v2/mmdm_compact_v2_complete.json) |
| `VisionJEV-v0.2-9B` *(ref)* | 9B BF16 | `100.0%` | `63.40%` (`2,607/4,112`) | — | `0.1425` | — | Published (`mmdm#2`) |
| `LightDecision-1 27B` *(ref #1)* | 27B | `100.0%` | `76.82%` | `35.86%` | `0.1152` | — | Published (`mmdm-v2`) |
| `HeyGen Decision-1` *(ref)* | Hosted API | `100.0%` | `69.94%` | `23.22%` | `0.1224` | — | Published (`mmdm-v2`) |
| `Jev 1.14.0` *(ref)* | Hosted API | `100.0%` | `67.17%` | `22.12%` | `0.1101` | — | Published (`mmdm-v2`) |
| `Gemini Decision 1` *(ref)* | Hosted API | `~99.6%` | `65.34%` | `22.59%` | `0.1098` | — | Published (`mmdm-v2`) |
| `Perplexity Decider-V1` *(ref)* | Hosted API | `100.0%` | `62.38%` | `21.48%` | `0.1555` | — | Published (`mmdm-v2`) |
| `Microsoft Decision-1` *(ref)* | Hosted API | `100.0%` | `61.36%` | `21.96%` | `0.2795` | — | Published (`mmdm-v2`) |
| `H2O-Lightning 4B` *(ref)* | 4B BF16 | `100.0%` | `58.29%` | `20.54%` | `0.3482` | — | Published (`mmdm-v2`) |
| `Decisio-Gemma-4-12B` *(ref)* | 12B BF16 | `100.0%` | `57.71%` | `18.17%` | `0.1627` | — | Published (`mmdm-v2`) |

*Honest caveats:* On `full_input` rows (`5,333/5,333` valid, zero truncation), Compact reached `64.20%` Hard Single (`52.05%` on `73` state-truncated rows; `42` oversized `>255`-option catalog rows exceeded the 32K pre-grouping budget and are counted wrong in `accuracy_all`). Strongest categories: `intent_routing 84.3%`, `evidence_validation 83.0%`, `tool_skill_selection 81.3%` (`71.8%` set), `code_database 80.3%`, `score_rubric 80.0%`, `deductive_reasoning 76.4%`, `world_knowledge 74.4%`, `policy_exception 72.5%`, `quantitative_temporal_reasoning 70.8%`. Soft-distribution Brier (`0.2492`) reflects uncalibrated `T=1.0` logits and remains a clear opportunity for post-GGUF temperature calibration. Official Benchmark Heaven submissions for sealed JevBench v1.8+ and Image JevBench v0.3.0 are open at [fstandhartinger/jevbench#252](https://github.com/fstandhartinger/jevbench/issues/252) and [#253](https://github.com/fstandhartinger/jevbench/issues/253).

---

## OpenChoice-9B v0.2.0 (historical release)

**Runtime labels matter.** The v0.2.0 public package serves merged GGUF Q4_K_M through llama.cpp. Older benchmark scores below were measured using PyTorch NF4/BF16 on an RTX 4060 and do not automatically transfer to the GGUF release. Comparator scores marked “published” are author-reported, not local reruns. No Jev parity or affiliation is claimed.

## GGUF runtime and quality

Pinned llama.cpp: `4364bf7232e65c34eca8d9500c5464389662de6b`. Text artifact SHA-256: `6d8eef23223c2f53a772fa5a945842569e2cd646261bcb0a354e6c0f4e5ee238`; Q8_0 projector: `44c7ddca015a856956bbf2ff4a88049a4bc1dcff47fabd93602f23554d307e0c`. Linux x86-64, Ryzen 9 7900X3D, 12 inference threads, 4,096-token context, 512-token microbatches, CPU repacking disabled. Measurements were made on a shared desktop, not an isolated machine.

| GGUF measurement | Result | Public evidence |
|---|---|---|
| Text weights | 5,629,108,704 bytes / 5.24 GiB | [CPU runtime record](results/runtime/gguf-q4-norepack.json) |
| Text peak process RSS | About 6.10 GiB | Same record; mapped weights included |
| Warm Choice/Noul at 300–600 tokens | About 1.7–3.3 s per decision | Same record; median of two independent uncached forwards per shape |
| Frozen feasibility panel | 178/200 correct (83/100 decision-panel + 95/100 SciQ); NF4 reference 174/200; 96% decision agreement | [Parity excerpt](results/runtime/frozen-parity.json), [raw 200-row predictions](results/runtime/gguf-q4-norepack-predictions.jsonl) |
| Q8_0 vision projector | 595.31 MiB; CPU text+vision peak RSS about 6.71 GiB | [Vision runtime record](results/runtime/vision-q4-q8_0.json) |
| Chart development set | 49/60 (Choice 30/30, Score 19/30), versus historical NF4 52/60 | [Raw 60-row predictions](results/runtime/vision-q4-q8_0-predictions.jsonl) |
| Four-layer optional CUDA profile | 1,926 MiB observed peak VRAM; CPU remains loaded; total peak RSS about 12.35 GiB | [Production GPU policy verification](results/runtime/production-gpu-verification.json) |

Vision timings in the lab: mean 4.16 s per Choice and 25.74 s per six-level Score, including repeated image encoding. The production bridge reuses image embeddings within a request; the [two-row integration verification](results/runtime/production-vision-verification.json) observed a 13.22 s standalone Score. These are different workloads/cache boundaries, not competing headline speeds. CPU/GPU probabilities differ. The 200-row panel is small and reused: its higher accuracy does not establish an improvement.

These runtime evidence files predate the public torch-free packaging cutover; the package uses identical GGUF/projector bytes and the pinned bridge. New release HTTP results are separately labeled below. Full benchmark dataset text is not redistributed; raw response ledgers retain IDs, request hashes, and outputs. No new training, calibration, or model selection is performed during release benchmarking.

**Public-package CPU verification:** a fresh copied source tree and newly compiled pinned runtime ran with `CUDA_VISIBLE_DEVICES=`, no Torch installed, and no GPU backend. The README Choice/Score/Noul request returned probabilities. [Clean CPU vision smoke](results/gguf-clean-vision-smoke.json) exercises Choice plus six-level Score images, matches archived GGUF probabilities to a maximum 1.25e-8 difference, and rejects a wrong asset hash. It used two low-priority threads under concurrent desktop work; its elapsed time is not a latency benchmark. HTTP remains text-only.

## GGUF release re-benchmarks

Frozen suites run against the public torch-free GGUF server, CPU-only at nice 10 with 12 threads. No training, retry, truncation, or outcome-based filtering. Loopback response ledgers omit dataset input text and retain request hashes. Errors count incorrect. Background desktop work, release checks, and low-priority rendering share the machine; recorded wall times are not isolated latency benchmarks.

| Suite | GGUF CPU (new) | Historical OpenChoice NF4 | Comparator | Evidence |
|---|---:|---:|---|---|
| SciQ official test, 1,000 | **95.3% (953/1000)**, zero errors | 95.6% (956/1000) | CLM NF4 58.7% (587/1000), locally measured previously | [Summary](results/gguf-sciq.json), [raw](results/gguf-sciq-predictions.jsonl) |
| Frozen 400-task decision panel | **80.25% (321/400)**, zero errors | 79.5% (318/400) | CLM NF4 44.5% (178/400), locally measured previously | [Summary](results/gguf-panel400.json), [raw](results/gguf-panel400-predictions.jsonl) |
| JevBench **legacy public 231**, easy + original + hard | **81.39% (188/231)**, zero errors | 77.49% (179/231), three errors | Published hosted Jev 1.13.0 86.6% (200/231) on those legacy tasks; not a paired local run | [Summary](results/gguf-jevbench.json), [raw](results/gguf-jevbench-predictions.jsonl) |
| Nimble public, 13 frozen subsets / 3,880 rows | **75.41% micro (2926/3880)**; **74.72% macro**; one runner-boundary error counted wrong | 74.97% micro (2909/3880), zero errors | Author-published Nimble 75.9% micro / 74.8% macro and Jev 77.3% / 76.0%; not locally remeasured | [Summary](results/gguf-nimble-public.json), [raw](results/gguf-nimble-public-predictions.jsonl) |

SciQ uses the identical frozen closed-book test rendering and answer order, without support passages. Its dataset hash matches the historical protocol. The new GGUF–historical CLM gap is 36.6 points; the old paired NF4 confidence interval does not apply. The benchmark process started before the final metadata-only model-identity change, so its returned name uses the old configuration fingerprint; every result also records the exact released GGUF hash. No inference arithmetic or model bytes changed.

Nimble uses the 13 exact public subset manifests (all 3,880 frozen payloads hash-checked). **Micro** is total correct / 3,880; **macro** is the unweighted mean of the 13 subset accuracies. The serving API uses native Score, unlike Nimble's enum/Choice rating path. The first runner was terminated by the tool's one-hour execution cap after 425 recorded Nimble rows. All recorded attempts were preserved; the first unrecorded boundary case is conservatively counted wrong without resubmission, and remaining rows continued under a no-timeout process. There were no HTTP inference errors among the 3,879 recorded responses. This disclosed infrastructure error is included in both accuracy denominators, not filtered out. [Ledger consistency checks](results/release-benchmark-checks.json).

The [release protocol](results/benchmark-protocol.json) records frozen input and scorer hashes. The panel has 100 examples per family: Aegis **88/100**, BoolQ **90/100**, HelpSteer2 **53/100**, and SNLI **90/100**. Those source families were seen during training; this is a release regression panel, not a new sealed holdout. JevBench reuses the upstream TypeSafe request construction and scorer, with no retries. Its public-task accuracy is not JevBench's broader composite ranking and does not establish Jev parity.

The historical public-task comparisons below are retained only as version-labeled archives. They do not establish current JevBench standing. The obsolete v1.4.2.2 field-ranking table has been removed; OpenChoice has no official v1.5.1 composite or sealed result.

**JevBench version boundary:** this is **legacy public 231**, with the harness byte-identical to the v1.4.2.2 legacy comparison / upstream `bb05a33`. A fresh upstream checkout at [`bb05a335bc809e61b20c0f745d25499a82b326fc`](https://github.com/fstandhartinger/jevbench/tree/bb05a335bc809e61b20c0f745d25499a82b326fc) has identical hashes for all three task files, the request adapter, scorer, and task loader; see the [compatibility receipt](results/jevbench-method-compatibility.json). **This is not a v1.5 measurement.** The [v1.5 method](https://github.com/fstandhartinger/jevbench/blob/bb05a335bc809e61b20c0f745d25499a82b326fc/docs/METHOD-v1.5-README.md) expands to 904 open decisions (601 published) plus 720 sealed, changes Noul/Score competence scoring, and uses different composite weights. Its scores cannot be substituted into this legacy-task comparison.

## Current official benchmark status

**OpenChoice: pending (sealed split requires maintainer submission).** JevBench v1.5.1 covers **904 open + 720 sealed decisions**; its official score is a four-axis composite, not accuracy. The current published comparator figures below were re-read from the [versioned aggregate](https://benchmarkheaven.com/api/jevbench/v1.5.1); [retained values and source hash](results/benchmarkheaven-v1.5.1.json). No OpenChoice legacy accuracy is plotted alongside them.

| Benchmark-pinned system | Official composite | Intelligence | I-open (904) | I-sealed (720) |
|---|---:|---:|---:|---:|
| Cygnet (blockbrain, frozen Gemma-4-12B-it) | 73.7 | 71.1 | 72.5 | 69.7 |
| Winnow-12B Q8 | 73.2 | 74.4 | 72.5 | 76.4 |
| Jev 1.13.0 (TypeSafe AI) | 72.1 | 72.0 | 71.5 | 72.5 |
| JevK5 v0.3 (4B) | 71.9 | 56.3 | 61.6 | 50.9 |
| Plumb-4B (crh225, JevK5 v0.2 + LoRA) | 71.6 | 55.8 | 60.9 | 50.8 |
| Jev-Omni (akhilaaa3, Gemma-4-12B merged) | 71.5 | 70.5 | 70.5 | 70.5 |
| decider-4b v2 (Mapika) | 71.3 | 55.8 | 61.7 | 49.8 |
| Imajev-4B (RTX 5090) | 70.4 | 53.5 | 56.2 | 50.7 |

These are maintainer-published results, not our reproductions. The benchmark row for decider is v2, not current-card v2.1; a score does not automatically carry over to a smaller GGUF variant. GLiNER2.5-Decide has no exact-artifact row and must not inherit GLiNER2.5-Multi’s result. See [the artifact/capability comparison](README.md#current-alternatives-artifacts-not-a-quality-ranking).

**New public rerun access:** the full upstream checkout, release assets, Benchmark Heaven pages, and public API exposed no runnable frozen v1.5 public task/scorer bundle or ImageJevBench v0.1.3 public image-task/assets/scorer bundle. The image release contains aggregates and explicitly excludes item text, images, answer keys and per-item outputs. The [access receipt](results/current-benchmark-access.json) records the checked sources and missing prerequisites. No local v1.5 open-Intelligence or ImageJevBench score is invented from unrelated tasks. ImageJevBench v0.1.3 has 228 public + 456 sealed items; local chart-development accuracy is not its score. The [release procedure](PUBLISHING.md#official-benchmark-heaven-evaluation) includes maintainer submission/access.

## Historical NF4 configuration

OpenChoice-9B is Qwen/Qwen3.5-9B (revision c202236235762e1c871ad0ccb60c8ee5ba337b9a, Apache-2.0) plus rank-16 LoRA (alpha 32), trained for 100 updates. Training processed 3,200 rows / 3,234,666 tokens with seed 20260921. Evaluation used NF4 weights, BF16 compute, CPU token-table offload, and one RTX 4060 8 GB. It directly predicts decision probabilities without text generation.

The five historical headline totals are retained in a [sanitized report excerpt](results/historical-nf4.json), with hashes of the full archived source reports. Every OpenChoice measurement in the remaining historical tables uses NF4 unless explicitly labeled otherwise.

## Head-to-head vs CLM-v0.1-8B

Both run NF4 on the same RTX 4060; protocols frozen before inference.

| Benchmark | OpenChoice-9B | CLM-v0.1-8B | Difference |
|---|---:|---:|---:|
| SciQ official test, 1,000 questions (held out from tuning/selection; exact/containment check found no overlap) | 95.6% (956/1000) | 58.7% (587/1000) | +36.9 pts; paired bootstrap 95% CI [+33.7, +40.2] |
| 400-task decision panel: 100 each Aegis 2.0 safety, BoolQ, HelpSteer2 score, SNLI; source families seen during training, panel previously used for final evaluation | 79.5% (318/400) | 44.5% (178/400) | +35.0 pts; 95% CI [+29.4, +40.9] |

## Legacy JevBench 231 public tasks: historical NF4

**Legacy JevBench 231 public tasks (harness pinned to v1.4.2.2), not a v1.5 score.** The tasks (easy 48 / original 72 / hard 111) have been frozen since v1.2; exact IDs matched the v1.2.8 published per-task outcomes.

| System | Accuracy | Status |
|---|---:|---|
| Jev 1.13.0 (TypeSafe hosted) | 86.6% (200/231) | published |
| SemIf (Qwen3.5-4B, formerly OpenJev) | 81.0% (187/231) | published |
| Bespoke-Nimble-9B (Qwen3.5-9B LoRA) | 79.7% (184/231) | published |
| OpenChoice-9B | 77.5% (179/231) | measured; 3 early configuration failures counted wrong |
| OpenChoice-4B (previous) | 63.2% (146/231) | measured |

OpenChoice-9B minus Jev: −9.1 pts, 95% CI [−13.3, −4.8]. Versus Nimble-9B: −2.2 pts, CI [−7.4, +3.1] (not significant). 4B→9B: +14.3 pts, CI [+9.4, +19.3]. Warm loopback HTTP median latency 0.25 s/decision (p95 1.95 s); no latency/cost comparison with Jev is made.

## Nimble public suite

3,880 rows across 13 public human-labeled datasets: Aegis2, BoolQ, Civil Comments, HelpSteer2, MASSIVE de/en, MultiNLI, PAWS, PubMedQA, SQuAD2, SummEval x2, VitaminC.

| System | Accuracy | Status |
|---|---:|---|
| Jev 1.13.0 | 77.3% | published; derived from rounded per-subset percentages |
| Bespoke-Nimble-9B | 75.9% | published; same derivation |
| OpenChoice-9B | 75.0% (2,909/3,880) | measured |
| OpenChoice-4B | 71.0% (2,753/3,880) | measured |

4B→9B: +4.0 pts, CI [+2.0, +5.6].

## Nimble evidence-324

Bespoke's held-out split, synthetic model-checked labels; in-domain for Nimble's 2,676-example training data.

| System | Accuracy | Status |
|---|---:|---|
| Jev 1.13.0 | 93.2% (302/324) | published |
| Jev 1.13.0 | 88.9% (288/324; 15 API errors counted wrong) | live rerun by us |
| Bespoke-Nimble-9B | 90.1% (292/324) | published |
| Qwen3.8-27B | 84.9% (275/324) | published |
| OpenChoice-9B | 73.1% (237/324) | measured |
| Qwen3.5-9B base, untuned | 66.4% (215/324) | published |
| Qwen3.5-4B | 61.4% (199/324) | published |

## Capabilities

### Per-task results on the Nimble public suite

OpenChoice measured; Jev and Nimble per-subset figures are author-published. (T) marks a task family that appears in OpenChoice training.

| Capability | Dataset (rows) | OpenChoice-9B | Jev 1.13 | Nimble-9B |
|---|---|---:|---:|---:|
| Safety moderation (T) | Aegis 2.0 (250) | 82.0% | 80.4% | 81.2% |
| Toxicity | Civil Comments (300) | 78.7% | 81.0% | 70.3% |
| Intent, English | MASSIVE en-US (350) | 86.0% | 87.4% | 86.9% |
| Intent, German | MASSIVE de-DE (350) | 84.0% | 86.9% | 83.4% |
| Natural-language inference | MultiNLI (299) | 83.9% | 82.9% | 85.3% |
| Fact verification | VitaminC (599) | 75.5% | 80.1% | 76.6% |
| Biomedical QA | PubMedQA (250) | 76.8% | 77.2% | 75.6% |
| Reading-comprehension yes/no (T) | BoolQ (300) | 86.7% | 89.7% | 86.0% |
| Answerability | SQuAD2 (299) | 77.9% | 82.9% | 80.6% |
| Paraphrase detection | PAWS (250) | 81.6% | 89.2% | 82.8% |
| Summary consistency score | SummEval consistency (144) | 80.6% | 81.2% | 75.7% |
| Helpfulness rating, exact 5-level score (T) | HelpSteer2 (249) | 41.4% | 34.1% | 39.0% |
| Summary relevance score | SummEval relevance (240) | 25.8% | 35.0% | 49.2% |

OpenChoice is above published Jev on three subsets: Aegis 2.0 and HelpSteer2, both trained families, and MultiNLI, which is not a training dataset but shares SNLI's task type.

### JevBench public task families

OpenChoice-9B only; samples are small. Perfect: tool selection 12/12, routing 12/12 (hard routing 5/5), extraction 24/24, fact 12/12, ordinal 12/12, adversarial 6/6, trap 8/8. Strong: policy 11/12, adequacy 11/12, intent 20/24, hard judging 14/17. Weak: temporal/numeric 4/15, ambiguity 2/7, trade-offs 2/6, long policies 9/19, probability 5/10, multi-hop 10/18.

### Development-set evidence

These rows were used for checkpoint selection, so they are not a sealed test.

- Historical NF4 chart reading: 52/60 synthetic chart questions (Choice 30/30, Score 22/30), versus 50/60 for the untuned Qwen3.5-9B read the same way. Charts share a generator with the 48 image rows in training. The new Q4_K_M + Q8_0 projector result is 49/60, above. Images work through the Python GGUF runtime on CPU; HTTP remains text-only. This is not broad photo/OCR/video evaluation.
- 20-way intent classification (CLINC, not a training source): 59/60. Emotion yes/no (GoEmotions, not trained): 51/60. Commonsense (WinoGrande, not trained): 46/60.

## Efficiency and cost

- Peak PyTorch GPU allocation: 3.7 GiB (NF4 + CPU token tables, RTX 4060 8 GB).
- Adapter download size: **160 MB (160,492,456 bytes; 153 MiB)**; Qwen3.5-9B base is separately required.
- **$3.82 training pilot on one A100**; the full pilot that produced this checkpoint, excluding prior research spending.
- Local inference has no per-call API fee; electricity and hardware are excluded.

## Methodology and caveats

These task-specific decision/classification results are not broad intelligence scores. Some comparison numbers are author-published, not independently rerun. The 400-task decision panel's source families appeared in training and the panel was previously used for final evaluation. SciQ was held out from tuning/selection and exact/containment overlap check found none, but upstream pretraining contamination was not assessed. Nimble evidence-324 uses synthetic model-checked labels and is in-domain for Nimble's training data. The exploratory upstream human labels did not receive new independent human review. Exact-text/group checks cannot prove absence of paraphrases or pretraining contamination. HelpSteer2 responses are model-generated and human-rated; integer ratings are rounded means, not unanimous ground truth or calibrated probabilities. Empty calibration/probe files provide no calibration evidence.

**Honesty:** Historical NF4 OpenChoice-9B trails Jev on every aggregate benchmark compared; it is ahead of published Jev on only 3 of 13 Nimble subsets. No claim of beating, matching, or parity with Jev, nor best-open-model status. Limits: uncalibrated confidence; English-centric training; text-only HTTP (CPU image input in Python); 4,096 tokens per forward; Choice at most 26 options; no sealed JevBench result or coding/tool-trajectory evaluation.