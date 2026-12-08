# OpenChoice v2

**Local CPU-first and `< 4 GiB` VRAM multimodal decision serving: probabilities, not generated prose.** OpenChoice v2 serves TypeSafe SDK 0.6-compatible `POST /v1/systemone` decisions — **Choice** (1–255 options), **Score** (1–52 ordered levels, categorical single-forward or independent), and **Noul** (scalar `P(true)`) — over pinned, patched `llama.cpp` GGUF models with optional **`--cpu-moe vram4g`** consumer GPU offload and native **HTTP + Python multimodal vision** (`images` via `libmtmd`).

This is an independent Apache-2.0 project, not Jev or a TypeSafe product. Source, runtime, and upstream model weights have separate licenses; see [NOTICE](NOTICE) and [License and attribution](#license-and-attribution).

## Verified OpenChoice v2 Model Lineup

All measured scores below are on the **frozen legacy `JevBench-231` public v1.2 tasks (`bb05a33`)** with `0` errors; see [RESULTS.md](RESULTS.md) for full receipts, SHA-256 ledgers, Wilson 95% CIs, and caveats.

| Package / Variant | Upstream Base & License | Footprint (GGUF) | Hardware Profile | Legacy `JevBench-231` (`bb05a33`) | Receipt |
|---|---|---|---|---:|---|
| **`OpenChoice v2 Ultra`** ([HF](https://huggingface.co/Lutr0/OpenChoice-v2-Ultra-31B-GGUF)) | `baselabs/bison-1` (60L Gemma-4-31B dense; MIT + Apache-2.0) | `19.12 GiB` `Q4_K_M` (`Q8_0` IO) + `1.12 GiB` `mmproj` | 24+ GB GPU or 32+ GB CPU RAM | **`95.24%` (`220/231` `fast2`)** / **`94.37%` (`218/231` `none`)** | [summary](results/v2/bison1_q4_auto_nc_merged_231_summary.json), [ledger](results/v2/bison1_q4_auto_nc_231_merged_ledger.jsonl) |
| **`OpenChoice v2 Pro`** ([HF](https://huggingface.co/Lutr0/OpenChoice-v2-Pro-26B-A4B-GGUF)) | `baselabs/groundhog-1` (30L Gemma-4-26B-A4B MoE; MIT + Apache-2.0) | `16.54 GiB` `Q4_K_M` + `1.11 GiB` `mmproj` (`25.75 GiB` `Q8_0`) | CPU (24–32 GB RAM) or **`< 4 GiB` VRAM GPU** (`--cpu-moe vram4g`: live `4,075 MiB = 3.98 GiB` in `Q8_0`, est. `2,385 MiB = 2.33 GiB` in `Q4_K_M`) | **`91.34%` (`211/231` `Q8_0` `auto_nc+fast2`)** / **`90.48%` (`209/231` `Q4_K_M` CPU)** | [Q8 replay](results/v2/groundhog1_q8_cuda_auto_nc_replay.json), [Q4 CPU](results/v2/groundhog1_q4_cpu_jevbench231_receipt.json) |
| **`OpenChoice v2 Compact`** ([HF](https://huggingface.co/Lutr0/OpenChoice-v2-Compact-9B-GGUF)) | `baselabs/elephant-1` (Qwen3.5-9B; MIT + Apache-2.0) + Path A LoRA (synthetic, Apache-2.0) | `5.99 GiB` `Q4_K_M` + `876 MiB` `mmproj` | 16 GB CPU-only laptop (`7.49 GiB` peak RSS) | **`87.45%` (`202/231` `Q4_K_M` CPU)** / `90.04%` (`208/231` LLM.int8 `block_nc`) | [Q4 CPU](results/v2/compact_v2_q4_cpu_jevbench231_receipt.json), [2×2 matrix](results/v2/compact_v2_path_a_block_nc_receipt.json) |
| **`Qwen4-35B-A3B`** *(zero-shot base)* | `Qwen/Qwen4-35B-A3B` (`ggml-org` GGUF; Apache-2.0) | `30.63 GiB` `Q4_K_M` + `586 MiB` `mmproj` | CPU (32 GB RAM) or **`< 4 GiB` VRAM GPU** (live **`3,863 MiB = 3.77 GiB`** text VRAM under `--cpu-moe vram4g`) | **`86.15%` (`199/231` `Q4_K_M` CPU, zero-shot)** | [Q4 CPU](results/v2/qwen4_35b_q4_cpu_jevbench231_receipt.json), [VRAM proof](results/v2/qwen4_35b_q4_cuda_vram4g_proof.json) |
| *Reference:* `gemini-decision-1` *(cloud)* | Google hosted API (`$345/1M`) | Hosted | Cloud | `92.21%` (`213/231`, published) | Published primary |
| *Reference:* `jev-1.13.0` *(cloud)* | TypeSafe hosted API | Hosted | Cloud | `86.58%` (`200/231`, published) | Published primary |
| *Reference:* `OpenChoice-9B v0.2.0` *(prior)* | `lutr0/OpenChoice-9B` (9B `Q4_K_M`) | `5.24 GiB` + `595 MiB` `mmproj` | 16 GB CPU laptop | `81.39%` (`188/231`, measured CPU) | [v0.2.0 receipt](results/gguf-jevbench.json) |

> **Important statistical, version, and provenance boundaries:**
> - `OpenChoice v2 Ultra` (`220/231` `fast2`, Wilson 95% CI `[91.68%, 97.32%]`; `218/231` `none`, CI `[90.61%, 96.68%]`) leads `gemini-decision-1` (`213/231 = 92.21%`) by **`+7` / `+5` items as a verified point estimate** on legacy `JevBench-231` (`bb05a33`). Because Google has not published per-item predictions, paired McNemar testing is unavailable and the single-sample Wilson CIs overlap `92.21%`. Official Benchmark Heaven submissions for sealed **JevBench v1.8+** and **Image JevBench v0.3.0** are open at [fstandhartinger/jevbench#252](https://github.com/fstandhartinger/jevbench/issues/252) and [#253](https://github.com/fstandhartinger/jevbench/issues/253).
> - **MMDM (`mmdm-v2`, Dec 2026, 5,448 questions):** `OpenChoice v2 Compact` (`5.99 GiB` 9B `Q4_K_M`, 32K context, `5,406/5,448 = 99.23%` valid coverage, `0` HTTP errors, `42` `fixed_fields_exceed_budget`) scored **`63.42%` (`2,608/4,112`)** Hard Single (`63.98%` valid), **`23.70%` (`150/633`)** Hard Multi-Select Set (above published `Gemini Decision 1` `22.59%`, `Jev 1.14.0` `22.12%`, and `HeyGen Decision-1` `23.22%`), and `Soft Brier = 0.2492` (`Score NMAE = 0.2193`); see [RESULTS.md](RESULTS.md#5-mmdm-mmdm-v2-5448-questions-dec-2026) and [mmdm_compact_v2_summary.json](results/v2/mmdm_compact_v2_summary.json).
> - `OpenChoice v2 Ultra` and `Pro` are verified local `Q4_K_M`/`Q8_0` GGUF ports + `gemma4-dense-only` mask patching + `auto_nc`/`fast2` serving over Base Labs' MIT-licensed weights (`baselabs/bison-1`, `baselabs/groundhog-1`), not models trained from scratch. Base Labs' model cards state their upstream training mix included *"public benchmark sets"*, so public `JevBench-231` items cannot be certified unseen during upstream post-training.
> - Published official Artificial Analysis Decision Index `v2.1` (`76.0` on upstream BF16/API `baselabs/bison-1` vs `66.0` on `gemini-decision-1`) is tracked separately in [RESULTS.md](RESULTS.md#artificial-analysis-decision-index-v21-official-vs-internal-replica) and is **never** mixed with our internal 6-axis AA-proxy replica scores.

---

## What Changed in OpenChoice v2

- **Exact-Logit Runtime ABI v2 (`openchoice/llamacpp_bridge.cpp` + `patches/gemma4-dense-only.patch`):** Pins `llama.cpp` `56354d960f6da37d0de1d52f3cc5254b24298423`, adds opt-in Gemma-4 dense-layer non-causal masking (`gemma4.attention.non_causal_dense=true`), supports `auto_nc` (`block_nc` up to `n_ubatch` with seamless `suffix_nc` streaming above), `fast2`/`cyclic` test-time symmetry pooling, Q8_0 KV cache (`--kv-q8`), Choice `1–255`, Score `1–52` (categorical single-forward or independent), and up to `1,000` questions per request. Existing `openchoice-gguf-v1` packages (`lutr0/OpenChoice-9B`) continue to load cleanly.
- **`< 4 GiB` Consumer GPU MoE Offload (`oc_open_v3 --cpu-moe vram4g`):** Pins routed MoE experts (+ PLE / token embeddings) to CPU RAM while running attention, shared experts, and output projection on CUDA Tensor Cores — verified live via `nvidia-smi` at **`3,863 MiB` (`3.77 GiB`)** on 30.63 GiB `Qwen4-35B-A3B Q4_K_M` and **`4,075 MiB` (`3.98 GiB`)** on 25.75 GiB `groundhog-1 Q8_0`.
- **Native HTTP & Python Multimodal Vision (`POST /v1/systemone` `images`):** Optional `images` field accepting base64 PNG/JPEG/WEBP data URIs or `ImageInput` objects, processed through `libmtmd` + SHA-256-verified frozen `mmproj` projectors with embedding caching, `fast2` view pooling, media placeholder injection protection, pure-stdlib image bomb guards (`<= 8192 px`, `<= 16 MP`, `<= 8 MiB` per image, `16 MiB` multimodal body cap while text-only stays `2 MiB`), strict SSRF/local-path rejection, and `0700` temp file cleanup. Verified **16/16** live counterfactual pixel flips across Ultra (Gemma-4-31B), Pro (Gemma-4-26B-A4B), Compact (Qwen3.5-9B), and Qwen4-35B-A3B ([RESULTS.md](RESULTS.md#4-multimodal-vision-verification-1616-live-counterfactual-proofs)).
- **Evaluation Harness, Ledger Replay & Colab-CU `gpugrab`:** Added `bench/` (immutable per-view logit ledgers, millisecond offline symmetry/calibration replay via `bench/replay_ledger.py`, parent-grouped sharding), `decision_training/` (Path A/B proper-loss trainers), `scripts/build_local_*.py` reproducible 1-command local builders, and `gpugrab/` (Colab Compute-Unit-first job orchestration with `allow_gce_overflow=false` by default).

---

## Quickstart

### 1. Native Linux (CPU or NVIDIA CUDA)

Requirements: Linux x86-64, [uv](https://docs.astral.sh/uv/), Git, Make, and a C++17 compiler (`sudo apt-get install git build-essential` on Debian/Ubuntu; `sudo dnf install git gcc-c++ make` on Fedora).

```sh
git clone https://github.com/lutr0/openchoice.git
cd openchoice

# Build pinned CPU runtime (or `bash scripts/build_llamacpp.sh cuda` with CUDA toolkit)
bash scripts/build_llamacpp.sh cpu
```

Download a prebuilt v2 package from Hugging Face (or rebuild locally via `scripts/build_local_*.py`):

```sh
# Option A: OpenChoice v2 Ultra (31B dense Q4_K_M + mmproj, 20.24 GiB; 32+ GB RAM / 24+ GB GPU)
uv run hf download Lutr0/OpenChoice-v2-Ultra-31B-GGUF --local-dir models/openchoice-v2-ultra-bison1-Q4_K_M

# Option B: OpenChoice v2 Pro (26B-A4B MoE Q4_K_M + mmproj, 17.65 GiB; CPU or <4 GiB VRAM GPU)
uv run hf download Lutr0/OpenChoice-v2-Pro-26B-A4B-GGUF --local-dir models/openchoice-v2-pro-groundhog1-Q4_K_M

# Option C: OpenChoice v2 Compact (9B Q4_K_M + mmproj, 6.85 GiB; 16 GB CPU laptop)
uv run hf download Lutr0/OpenChoice-v2-Compact-9B-GGUF --local-dir models/openchoice-v2-compact-Q4_K_M
```

Serve locally:

```sh
# Ultra (32+ GB CPU or 24+ GB GPU)
uv run python -m openchoice.server \
  --model models/openchoice-v2-ultra-bison1-Q4_K_M \
  --symmetry fast2 --max-context 8192 --kv-q8 --gpu auto --port 8768

# Pro or Qwen4-35B-A3B under < 4 GiB consumer GPU VRAM (text)
uv run python -m openchoice.server \
  --model models/openchoice-v2-pro-groundhog1-Q4_K_M \
  --gpu force --cpu-moe vram4g --kv-q8 --max-context 8192 --threads 4 --port 8768

# Compact v2 on any 16 GB CPU-only laptop (text + multimodal HTTP /v1/systemone)
uv run python -m openchoice.server \
  --model models/openchoice-v2-compact-Q4_K_M \
  --gpu off --symmetry fast2 --threads 4 --port 8768
```

### 2. Send a Decision (Text or Multimodal Vision)

```sh
curl --fail http://127.0.0.1:8768/health

# Choice + Score + Noul in one forward
curl --fail http://127.0.0.1:8768/v1/systemone \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "openchoice-latest",
    "state": "My card was charged twice. Please refund the duplicate payment.",
    "questions": {
      "topic": {
        "type": "choice",
        "instructions": "Classify the message.",
        "criteria": {"billing": "Billing and refunds", "weather": "Weather forecast"}
      },
      "severity": {
        "type": "score",
        "instructions": "Rate the payment problem.",
        "criteria": ["No payment problem", "A duplicate charge requiring a refund"]
      },
      "duplicate": {
        "type": "noul",
        "instructions": "Was the customer charged twice?"
      }
    }
  }'
```

To include images over HTTP (on any package with an attached `mmproj`), pass `"images": ["data:image/png;base64,..."]` alongside `state` and `questions`:

```sh
IMG_B64=$(base64 -w0 chart.png)
curl --fail http://127.0.0.1:8768/v1/systemone \
  -H 'Content-Type: application/json' \
  -d "{
    \"model\": \"openchoice-latest\",
    \"state\": \"Inspect the attached image.\",
    \"images\": [\"data:image/png;base64,${IMG_B64}\"],
    \"questions\": {
      \"color\": {
        \"type\": \"choice\",
        \"instructions\": \"What is the dominant color?\",
        \"criteria\": {\"red\": \"Red\", \"blue\": \"Blue\", \"green\": \"Green\"}
      }
    }
  }"
```

Native loopback binding (`127.0.0.1`) makes `OPENCHOICE_API_KEY` optional; non-loopback binding requires `OPENCHOICE_API_KEY`. Remote URLs and local filesystem paths in HTTP `images` are rejected to prevent SSRF and local file disclosure.

### 3. Docker (CPU, Linux Containers)

Build a portable CPU container image (`PORTABLE=1`, `GGML_NATIVE=OFF`, no PyTorch/CUDA/compiler in runtime layer, non-root UID 10001, requires `OPENCHOICE_API_KEY`):

```sh
docker build -t openchoice:cpu .
docker volume create openchoice-model
docker run --rm --mount type=volume,source=openchoice-model,target=/models openchoice:cpu download lutr0/OpenChoice-9B
docker run --rm --entrypoint python openchoice:cpu -c "import secrets; print('OPENCHOICE_API_KEY=' + secrets.token_hex(32))" > openchoice.env
docker run -d --name openchoice --env-file openchoice.env -p 127.0.0.1:8768:8768 \
  --mount type=volume,source=openchoice-model,target=/models,readonly openchoice:cpu
```

Bind-mount any local v2 package directory (`--mount type=bind,source=/abs/path/to/pkg,target=/models,readonly`) to serve v2 packages in Docker. See [PUBLISHING.md](PUBLISHING.md) for container notes and platform verification scope.

---

## Fine-Tuning & Custom Decision Adaptation

Install training dependencies only when needed (`--group train` keeps serving torch-free):

```sh
uv run --group train python -m openchoice.finetune --help
```

See [FINETUNING.md](FINETUNING.md) for v1 LoRA → GGUF fine-tuning, and [decision_training/](decision_training/) + [scripts/colab_t4_train_path_a.py](scripts/colab_t4_train_path_a.py) for OpenChoice v2 proper-loss / mask-adaptation training and exact FP32 safetensors LoRA merging.

---

## Verification & Tests

Run the full offline test suite (runtime ABI v2, API contract, vision guards, benchmark harness, training losses, and `gpugrab`):

```sh
uv run --group dev python -m unittest discover -s tests -p 'test_*.py'
```

Live HTTP verification helpers:

```sh
# End-to-end server check (health, determinism, Choice/Score/Noul)
uv run --group dev python scripts/verify_local_server.py --model models/openchoice-v2-compact-Q4_K_M

# Live counterfactual HTTP multimodal vision check (4 pixel cases)
uv run --group dev python scripts/verify_vision_e2e.py --model models/openchoice-v2-compact-Q4_K_M
```

---

## License and Attribution

- **OpenChoice v2 code & `patches/gemma4-dense-only.patch`:** **Apache-2.0** ([LICENSE](LICENSE)).
- **Inference runtime:** `ggml-org/llama.cpp@56354d960f6da37d0de1d52f3cc5254b24298423` (**MIT License**), built locally from source; no precompiled binaries are distributed in this repository.
- **OpenChoice v2 model packages (`MIT + Apache-2.0`):**
  - `OpenChoice v2 Ultra` (`baselabs/bison-1`) & `OpenChoice v2 Pro` (`baselabs/groundhog-1`): **Apache-2.0** upstream bases (`google/gemma-4-31B-it`, `google/gemma-4-26B-A4B-it`, © Google DeepMind) + **MIT License** decision post-training (`baselabs/bison-1`, `baselabs/groundhog-1`, © Base Labs / Baseten).
  - `OpenChoice v2 Compact`: **Apache-2.0** base (`Qwen/Qwen3.5-9B`, © Alibaba Cloud) + **MIT License** specialist (`baselabs/elephant-1`, © Base Labs / Baseten) + **Apache-2.0** OpenChoice Path A LoRA trained 100% on internally generated synthetic worlds ([decision_training/path_a_data.py](decision_training/path_a_data.py)).
  - `Qwen4-35B-A3B` baseline: **Apache-2.0** (`Qwen/Qwen4-35B-A3B`, © Alibaba Cloud; GGUF via `ggml-org/Qwen4-35B-A3B-GGUF`).
- **Historical `OpenChoice-9B v0.2.0` weights (`lutr0/OpenChoice-9B`):** Separate **CC-BY-SA-4.0** declaration retained in [NOTICE](NOTICE) due to v0.2.0's BoolQ/SNLI training data; v2 packages do not use those datasets.

See [RESULTS.md](RESULTS.md) for complete benchmark tables, receipts, and caveats, and [NOTICE](NOTICE) for full third-party attribution.
