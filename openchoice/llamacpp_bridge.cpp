// Pinned llama.cpp C ABI v2: exact final-token logits, no sampling or generation.
//
// v1 entry points (oc_open/oc_eval/oc_save_prefix/oc_restore_prefix/oc_media_*)
// keep their contracts. v2 adds a configurable context (oc_open_v2), one shared
// prefix decoded once on seq 0 (oc_prefix), and fan-out scoring of many suffix
// branches as parallel sequences that copy only the prefix tip (oc_fork_eval).
#include "llama.h"
#include "mtmd.h"
#include "mtmd-helper.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>
#include <mutex>
#include <regex>
#include <string>
#include <utility>
#include <vector>

// llama_batch/llama_decode are deprecated upstream in favour of the still
// experimental llama_batch_ext API, which cannot yet return per-index logits.
// The legacy API is fully functional at the pinned revision.
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"

namespace {
constexpr int v1_context_tokens = 4096;
constexpr int v1_microbatch_tokens = 512;
constexpr int default_context_tokens = 16384;
constexpr int default_microbatch_tokens = 512;
constexpr int default_sequences = 32;
constexpr int max_sequences = 256;   // LLAMA_MAX_SEQ
constexpr int max_answers = 255;
constexpr int cancelled = -200;
// Status codes (negative). Values below -100 are bridge-defined.
constexpr int bad_argument = -100;
constexpr int no_logits = -101;
constexpr int too_long = -106;
constexpr int non_causal_overflow = -110;
constexpr int memory_rewind_failed = -111;
constexpr int lora_load_failed = -120;
constexpr int lora_apply_failed = -121;

struct Session {
    llama_model * model = nullptr;
    llama_context * ctx = nullptr;
    llama_batch batch{};
    mtmd_context * vision = nullptr;
    mtmd_input_chunks * chunks = nullptr;
    std::string projector;
    int threads = 12;
    int gpu_layers = 0;
    int n_ctx = v1_context_tokens;
    int n_ubatch = v1_microbatch_tokens;
    int n_seq_max = 1;
    int vocab = 0;
    ggml_abort_callback abort = nullptr;
    void * abort_data = nullptr;
    std::vector<uint8_t> prefix;
    int prefix_tokens = 0;      // v1 saved-state prefix length, or v2 seq-0 prefix length
    int expanded_tokens = 0;
    llama_adapter_lora * lora = nullptr;
    std::vector<std::string> cpu_override_patterns;
    std::vector<llama_model_tensor_buft_override> cpu_overrides;
    std::vector<std::pair<std::string, std::vector<float>>> images;
    ~Session() {
        if (chunks) mtmd_input_chunks_free(chunks);
        if (vision) mtmd_free(vision);
        if (batch.token) llama_batch_free(batch);
        if (ctx) llama_free(ctx);
        if (lora) llama_adapter_lora_free(lora);
        if (model) llama_model_free(model);
    }
    bool stopped() const { return abort && abort(abort_data); }
    llama_memory_t memory() const { return llama_get_memory(ctx); }
};
void private_log(ggml_log_level, const char *, void *) {
    // Native diagnostics can contain request data, including on normal aborts.
    // Failures propagate through C ABI status codes; only GPU state transitions
    // are logged by Python. Do not emit per-request backend diagnostics.
}
void initialize() {
    static std::once_flag init;
    std::call_once(init, [] {
        llama_log_set(private_log, nullptr);
        ggml_log_set(private_log, nullptr);
        mtmd_helper_log_set(private_log, nullptr);
        llama_backend_init();
    });
}
int gather(const Session & s, const float * logits, const int32_t * answers, int count, float * output) {
    if (!logits) return no_logits;
    for (int i = 0; i < count; ++i) {
        if (answers[i] < 0 || answers[i] >= s.vocab) return bad_argument;
        output[i] = logits[answers[i]];
    }
    return 0;
}
int read_logits(Session & s, const int32_t * answers, int count, float * output) {
    if (count < 0 || count > max_answers) return bad_argument;
    return gather(s, llama_get_logits_ith(s.ctx, -1), answers, count, output);
}
// Full-vocabulary log partition function, accumulated in double precision.
double log_partition(const float * logits, int vocab) {
    float peak = -INFINITY;
    for (int i = 0; i < vocab; ++i) peak = std::max(peak, logits[i]);
    if (!std::isfinite(peak)) return peak;
    double total = 0.0;
    for (int i = 0; i < vocab; ++i) total += std::exp(static_cast<double>(logits[i]) - peak);
    return peak + std::log(total);
}
void put(llama_batch & batch, int index, llama_token token, llama_pos pos, llama_seq_id seq, bool output) {
    batch.token[index] = token;
    batch.pos[index] = pos;
    batch.n_seq_id[index] = 1;
    batch.seq_id[index][0] = seq;
    batch.logits[index] = output;
}
void clear(Session & s) {
    if (s.chunks) { mtmd_input_chunks_free(s.chunks); s.chunks = nullptr; }
    s.expanded_tokens = 0;
    std::fill(s.prefix.begin(), s.prefix.end(), 0);
    s.prefix.clear();
    s.prefix_tokens = 0;
    for (auto & entry : s.images) std::fill(entry.second.begin(), entry.second.end(), 0);
    s.images.clear();
    std::fill(s.batch.token, s.batch.token + s.n_ctx, 0);
    llama_memory_clear(s.memory(), true);
    llama_set_causal_attn(s.ctx, true);
}
}

extern "C" {
int oc_abi_version() { return 2; }
int oc_has_gpu() { initialize(); return llama_supports_gpu_offload(); }

void * oc_open_v3(const char * model, const char * projector, int threads, int gpu_layers,
                  int n_ctx, int n_ubatch, int n_seq_max, int kv_q8, const char * cpu_patterns,
                  ggml_abort_callback abort, void * abort_data) {
    try {
        initialize();
        if (n_ctx <= 0) n_ctx = default_context_tokens;
        if (n_ubatch <= 0) n_ubatch = default_microbatch_tokens;
        if (n_seq_max <= 0) n_seq_max = default_sequences;
        if (!model || threads < 1 || gpu_layers < 0 || (gpu_layers && !llama_supports_gpu_offload())) return nullptr;
        if (n_ubatch > n_ctx || n_seq_max > max_sequences) return nullptr;
        auto s = std::make_unique<Session>();
        s->threads = threads;
        s->gpu_layers = gpu_layers;
        s->projector = projector ? projector : "";
        s->abort = abort;
        s->abort_data = abort_data;
        s->n_ctx = n_ctx;
        s->n_ubatch = n_ubatch;
        s->n_seq_max = n_seq_max;
        auto mp = llama_model_default_params();
        mp.n_gpu_layers = gpu_layers;
        mp.use_extra_bufts = false;
        if (cpu_patterns && cpu_patterns[0] != '\0') {
            const size_t max_ov = llama_max_tensor_buft_overrides();
            std::string raw(cpu_patterns);
            size_t start = 0;
            while (start <= raw.size()) {
                const size_t sep = raw.find(';', start);
                const std::string pat = (sep == std::string::npos) ? raw.substr(start) : raw.substr(start, sep - start);
                if (!pat.empty()) {
                    std::regex compiled(pat);
                    (void)compiled;
                    if (s->cpu_override_patterns.size() + 1 >= max_ov) return nullptr;
                    s->cpu_override_patterns.push_back(pat);
                }
                if (sep == std::string::npos) break;
                start = sep + 1;
            }
            if (!s->cpu_override_patterns.empty()) {
                s->cpu_overrides.reserve(s->cpu_override_patterns.size() + 1);
                for (const auto & pat : s->cpu_override_patterns) {
                    s->cpu_overrides.push_back({pat.c_str(), ggml_backend_cpu_buffer_type()});
                }
                s->cpu_overrides.push_back({nullptr, nullptr});
                mp.tensor_buft_overrides = s->cpu_overrides.data();
            }
        }
        s->model = llama_model_load_from_file(model, mp);
        if (!s->model) return nullptr;
        s->vocab = llama_vocab_n_tokens(llama_model_get_vocab(s->model));
        auto cp = llama_context_default_params();
        cp.n_ctx = cp.n_batch = n_ctx;
        cp.n_ubatch = n_ubatch;
        cp.n_seq_max = n_seq_max;
        // One unified KV buffer: forked branches share the prefix cells by
        // metadata (seq_cp is a cell-tag copy, never a buffer copy).
        cp.kv_unified = n_seq_max > 1;
        cp.n_threads = cp.n_threads_batch = threads;
        cp.offload_kqv = cp.op_offload = gpu_layers > 0;
        cp.no_perf = true;
        cp.abort_callback = abort;
        cp.abort_callback_data = abort_data;
        if (kv_q8) {
            // Quantized V cache requires flash attention.
            cp.type_k = cp.type_v = GGML_TYPE_Q8_0;
            cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        }
        s->ctx = llama_init_from_model(s->model, cp);
        if (!s->ctx) return nullptr;
        s->batch = llama_batch_init(n_ctx, 0, 1);
        return s.release();
    } catch (...) { return nullptr; }
}
void * oc_open_v2(const char * model, const char * projector, int threads, int gpu_layers,
                  int n_ctx, int n_ubatch, int n_seq_max, int kv_q8,
                  ggml_abort_callback abort, void * abort_data) {
    return oc_open_v3(model, projector, threads, gpu_layers,
                      n_ctx, n_ubatch, n_seq_max, kv_q8, nullptr, abort, abort_data);
}
void * oc_open(const char * model, const char * projector, int threads, int gpu_layers,
               ggml_abort_callback abort, void * abort_data) {
    return oc_open_v2(model, projector, threads, gpu_layers,
                      v1_context_tokens, v1_microbatch_tokens, 1, 0, abort, abort_data);
}
void oc_close(void * handle) { delete static_cast<Session *>(handle); }
void oc_clear(void * handle) { clear(*static_cast<Session *>(handle)); }
int oc_eval(void * handle, const int32_t * tokens, int count, int position, int reset,
            const int32_t * answers, int answer_count, float * output) {
    auto & s = *static_cast<Session *>(handle);
    if (count <= 0 || position < 0 || count + position > s.n_ctx) return bad_argument;
    llama_set_causal_attn(s.ctx, true);
    if (reset) llama_memory_clear(s.memory(), true);
    // Microbatch-sized decodes; also bounds CUDA cancellation latency,
    // because upstream's abort callback is CPU-only.
    for (int start = 0; start < count; start += s.n_ubatch) {
        if (s.stopped()) return cancelled;
        const int n = std::min(s.n_ubatch, count - start);
        s.batch.n_tokens = n;
        for (int i = 0; i < n; ++i) {
            const int token = tokens[start + i];
            if (token < 0 || token >= s.vocab) return bad_argument;
            put(s.batch, i, token, position + start + i, 0, answer_count > 0 && start + i + 1 == count);
        }
        const int status = llama_decode(s.ctx, s.batch);
        if (s.stopped()) return cancelled;
        if (status) return status;
    }
    return answer_count > 0 ? read_logits(s, answers, answer_count, output) : 0;
}
size_t oc_save_prefix(void * handle, int count) {
    auto & s = *static_cast<Session *>(handle);
    if (count <= 0 || count % s.n_ubatch || count >= s.n_ctx) return 0;
    try {
        s.prefix.resize(llama_state_seq_get_size(s.ctx, 0));
        const auto written = llama_state_seq_get_data(s.ctx, s.prefix.data(), s.prefix.size(), 0);
        if (written != s.prefix.size()) return 0;
        s.prefix_tokens = count;
        return written;
    } catch (...) { return 0; }
}
int oc_restore_prefix(void * handle) {
    auto & s = *static_cast<Session *>(handle);
    if (s.prefix.empty()) return -1;
    llama_memory_clear(s.memory(), true);
    return llama_state_seq_set_data(s.ctx, s.prefix.data(), s.prefix.size(), 0) == s.prefix.size()
        ? s.prefix_tokens : -1;
}

// Decode a shared prefix once on seq 0 at positions 0..count-1. With
// causal == 0 the prefix must fit one microbatch so it is truly bidirectional.
int oc_prefix(void * handle, const int32_t * tokens, int count, int causal) {
    auto & s = *static_cast<Session *>(handle);
    try {
        if (count < 0 || count >= s.n_ctx || (count && !tokens)) return bad_argument;
        if (!causal && count > s.n_ubatch) return non_causal_overflow;
        llama_memory_clear(s.memory(), true);
        llama_set_causal_attn(s.ctx, causal != 0);
        s.prefix_tokens = 0;
        for (int start = 0; start < count; start += s.n_ubatch) {
            if (s.stopped()) return cancelled;
            const int n = std::min(s.n_ubatch, count - start);
            s.batch.n_tokens = n;
            for (int i = 0; i < n; ++i) {
                const int token = tokens[start + i];
                if (token < 0 || token >= s.vocab) return bad_argument;
                put(s.batch, i, token, start + i, 0, false);
            }
            const int status = llama_decode(s.ctx, s.batch);
            if (s.stopped()) return cancelled;
            if (status) return status;
        }
        s.prefix_tokens = count;
        return 0;
    } catch (const std::bad_alloc &) { return -3; }
      catch (...) { return -107; }
}

// Score n_questions suffix branches that all continue the seq-0 prefix.
// suffix_flat holds the branches back to back (suffix_lens[q] >= 1 tokens each);
// answer_ids_flat/out_logits_flat hold answer_counts[q] entries per branch;
// out_logz[q] receives logsumexp over the full vocabulary at the branch tip.
int oc_fork_eval(void * handle, const int32_t * suffix_flat, const int32_t * suffix_lens, int n_questions,
                 int causal, const int32_t * answer_ids_flat, const int32_t * answer_counts,
                 float * out_logits_flat, float * out_logz) {
    auto & s = *static_cast<Session *>(handle);
    try {
        if (n_questions <= 0 || !suffix_flat || !suffix_lens || !answer_counts || !out_logz) return bad_argument;
        std::vector<int> token_offset(n_questions + 1, 0), answer_offset(n_questions + 1, 0);
        const int room = s.n_ctx - s.prefix_tokens;
        for (int q = 0; q < n_questions; ++q) {
            const int n = suffix_lens[q], a = answer_counts[q];
            if (n <= 0 || a < 0 || a > max_answers) return bad_argument;
            if (n > room) return too_long;
            if (!causal && n > s.n_ubatch) return non_causal_overflow;
            token_offset[q + 1] = token_offset[q] + n;
            answer_offset[q + 1] = answer_offset[q] + a;
        }
        if (answer_offset[n_questions] && (!answer_ids_flat || !out_logits_flat)) return bad_argument;
        for (int i = 0; i < token_offset[n_questions]; ++i) {
            if (suffix_flat[i] < 0 || suffix_flat[i] >= s.vocab) return bad_argument;
        }
        llama_set_causal_attn(s.ctx, causal != 0);
        auto mem = s.memory();
        // Seq 0 keeps the prefix; branches use seqs 1..wave. With a single
        // sequence, branches reuse seq 0 and are rewound to the prefix tip.
        const bool shared = s.n_seq_max > 1;
        const int wave_max = std::max(1, s.n_seq_max - 1);
        std::vector<int> wave;           // question indices in this wave
        std::vector<int> endpoint;       // batch index of each branch tip within its decode
        for (int next = 0; next < n_questions;) {
            // Form a wave limited by free sequences and remaining KV cells.
            wave.clear();
            int cells = 0;
            while (next < n_questions && static_cast<int>(wave.size()) < wave_max
                   && cells + suffix_lens[next] <= room) {
                cells += suffix_lens[next];
                wave.push_back(next++);
            }
            for (size_t j = 0; j < wave.size(); ++j) {
                const llama_seq_id seq = shared ? static_cast<llama_seq_id>(j + 1) : 0;
                // Tip-only copy of the prefix: never rewinds recurrent state.
                if (shared && s.prefix_tokens > 0) llama_memory_seq_cp(mem, 0, seq, -1, -1);
            }
            // Pack branches into decodes: one per wave when causal (llama.cpp
            // splits microbatches), or microbatch-bounded groups when
            // non-causal so each branch sits whole in one ubatch. Distinct
            // sequence ids keep sibling branches from attending to each other.
            const int limit = causal ? s.n_ctx : s.n_ubatch;
            for (size_t first = 0; first < wave.size();) {
                if (s.stopped()) return cancelled;
                size_t last = first;
                int n_tokens = 0;
                endpoint.clear();
                while (last < wave.size() && n_tokens + suffix_lens[wave[last]] <= limit
                       && (shared || last == first)) {
                    const int q = wave[last];
                    const llama_seq_id seq = shared ? static_cast<llama_seq_id>(last + 1) : 0;
                    for (int i = 0; i < suffix_lens[q]; ++i) {
                        put(s.batch, n_tokens + i, suffix_flat[token_offset[q] + i],
                            s.prefix_tokens + i, seq, i + 1 == suffix_lens[q]);
                    }
                    n_tokens += suffix_lens[q];
                    endpoint.push_back(n_tokens - 1);
                    ++last;
                }
                s.batch.n_tokens = n_tokens;
                const int status = llama_decode(s.ctx, s.batch);
                if (s.stopped()) return cancelled;
                if (status) return status;
                for (size_t j = first; j < last; ++j) {
                    const int q = wave[j];
                    const float * logits = llama_get_logits_ith(s.ctx, endpoint[j - first]);
                    if (!logits) return no_logits;
                    const int gathered = gather(s, logits, answer_ids_flat + answer_offset[q], answer_counts[q],
                                                out_logits_flat + answer_offset[q]);
                    if (gathered) return gathered;
                    out_logz[q] = static_cast<float>(log_partition(logits, s.vocab));
                }
                if (!shared && !llama_memory_seq_rm(mem, 0, s.prefix_tokens, -1)) return memory_rewind_failed;
                first = last;
            }
            if (shared) {
                for (size_t j = 0; j < wave.size(); ++j) llama_memory_seq_rm(mem, static_cast<llama_seq_id>(j + 1), -1, -1);
            }
        }
        return 0;
    } catch (const std::bad_alloc &) { return -3; }
      catch (...) { return -107; }
}

// Load (or with an empty path, remove) one runtime GGUF LoRA adapter.
int oc_lora(void * handle, const char * lora_path, float scale) {
    auto & s = *static_cast<Session *>(handle);
    try {
        if (!lora_path || !*lora_path) {
            if (llama_set_adapters_lora(s.ctx, nullptr, 0, nullptr)) return lora_apply_failed;
            if (s.lora) { llama_adapter_lora_free(s.lora); s.lora = nullptr; }
            return 0;
        }
        if (!std::isfinite(scale)) return bad_argument;
        llama_adapter_lora * adapter = llama_adapter_lora_init(s.model, lora_path);
        if (!adapter) return lora_load_failed;
        if (llama_set_adapters_lora(s.ctx, &adapter, 1, &scale)) {
            llama_adapter_lora_free(adapter);
            return lora_apply_failed;
        }
        if (s.lora) llama_adapter_lora_free(s.lora);
        s.lora = adapter;
        llama_memory_clear(s.memory(), true);
        s.prefix_tokens = 0;
        return 0;
    } catch (...) { return lora_load_failed; }
}

int oc_media_prepare(void * handle, const char * text, const char * const * paths,
                     const char * const * hashes, int image_count, int image_token,
                     int32_t * expanded, int capacity) {
    auto & s = *static_cast<Session *>(handle);
    try {
        if (s.stopped()) return cancelled;
        if (!s.vision) {
            if (s.projector.empty()) return -102;
            auto params = mtmd_context_params_default();
            // Projector follows the text model: CPU unless layers are offloaded.
            params.use_gpu = s.gpu_layers > 0;
            params.n_threads = s.threads;
            params.warmup = params.print_timings = false;
            char arch[64] = {0};
            if (llama_model_meta_val_str(s.model, "general.architecture", arch, sizeof arch) > 0
                && std::strncmp(arch, "qwen", 4) == 0) {
                // Exact HF Qwen3.5 image processor limits (32x32 pixels per token).
                params.image_min_tokens = 64;
                params.image_max_tokens = 16384;
            }
            // Other projectors (e.g. Gemma 4 vision) use their GGUF defaults.
            s.vision = mtmd_init_from_file(s.projector.c_str(), s.model, params);
            if (!s.vision) return -102;
        }
        if (s.chunks) mtmd_input_chunks_free(s.chunks);
        s.chunks = mtmd_input_chunks_init();
        s.expanded_tokens = 0;
        if (s.images.empty()) s.images.reserve(image_count);
        using Bitmap = std::unique_ptr<mtmd_bitmap, decltype(&mtmd_bitmap_free)>;
        std::vector<Bitmap> owned;
        std::vector<const mtmd_bitmap *> bitmaps;
        owned.reserve(image_count);
        bitmaps.reserve(image_count);
        for (int i = 0; i < image_count; ++i) {
            auto wrapper = mtmd_helper_bitmap_init_from_file(s.vision, paths[i], false, mtmd_helper_init_opt_default());
            owned.emplace_back(wrapper.bitmap, mtmd_bitmap_free);
            if (!wrapper.bitmap || wrapper.video_ctx) return -103;
            mtmd_bitmap_set_id(wrapper.bitmap, hashes[i]);
            bitmaps.push_back(wrapper.bitmap);
        }
        mtmd_input_text input{text, std::strlen(text), false, true};
        const int status = mtmd_tokenize(s.vision, s.chunks, &input, bitmaps.data(), bitmaps.size());
        if (status) return -104;
        for (size_t i = 0; i < mtmd_input_chunks_size(s.chunks); ++i) {
            const auto * chunk = mtmd_input_chunks_get(s.chunks, i);
            const auto kind = mtmd_input_chunk_get_type(chunk);
            size_t n = 0;
            if (kind == MTMD_INPUT_CHUNK_TYPE_TEXT) {
                const auto * tokens = mtmd_input_chunk_get_tokens_text(chunk, &n);
                if (n > static_cast<size_t>(capacity - s.expanded_tokens)) return too_long;
                std::copy_n(tokens, n, expanded + s.expanded_tokens);
            } else if (kind == MTMD_INPUT_CHUNK_TYPE_IMAGE) {
                n = mtmd_input_chunk_get_n_tokens(chunk);
                if (n > static_cast<size_t>(capacity - s.expanded_tokens)) return too_long;
                std::fill_n(expanded + s.expanded_tokens, n, image_token);
            } else return -105;
            s.expanded_tokens += static_cast<int>(n);
        }
        return s.expanded_tokens;
    } catch (const std::bad_alloc &) { return -3; }
      catch (...) { return -107; }
}
int oc_media_eval(void * handle, const int32_t * answers, int count, float * output) {
    auto & s = *static_cast<Session *>(handle);
    try {
        if (!s.chunks || s.expanded_tokens > s.n_ctx) return bad_argument;
        llama_set_causal_attn(s.ctx, true);
        llama_memory_clear(s.memory(), true);
        llama_pos past = 0;
        const size_t chunks = mtmd_input_chunks_size(s.chunks);
        for (size_t i = 0; i < chunks; ++i) {
            if (s.stopped()) return cancelled;
            const auto * chunk = mtmd_input_chunks_get(s.chunks, i);
            int status;
            if (mtmd_input_chunk_get_type(chunk) == MTMD_INPUT_CHUNK_TYPE_IMAGE) {
                const char * id = mtmd_input_chunk_get_id(chunk);
                if (!id) return -108;
                auto found = std::find_if(s.images.begin(), s.images.end(),
                    [id](const auto & image) { return image.first == id; });
                if (found == s.images.end()) {
                    status = mtmd_encode_chunk(s.vision, chunk);
                    if (status) return status;
                    if (s.stopped()) return cancelled;
                    const size_t size = llama_model_n_embd_inp(s.model) * mtmd_input_chunk_get_n_tokens(chunk);
                    const float * data = mtmd_get_output_embd(s.vision);
                    s.images.emplace_back(id, std::vector<float>(data, data + size));
                    found = s.images.end() - 1;
                }
                status = mtmd_helper_decode_image_chunk(s.vision, s.ctx, chunk,
                    found->second.data(), past, 0, s.n_ubatch, &past, nullptr, nullptr);
            } else {
                status = mtmd_helper_eval_chunk_single(s.vision, s.ctx, chunk,
                    past, 0, s.n_ubatch, i + 1 == chunks, &past);
            }
            if (s.stopped()) return cancelled;
            if (status) return status;
        }
        return read_logits(s, answers, count, output);
    } catch (const std::bad_alloc &) { return -3; }
      catch (...) { return -109; }
}
}
