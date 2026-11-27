// residual_reader: residual read-out and steered next-token read-out of the steering studies.
//
// The vectors against the false version and against the invitation were read with this program
// without the early return marked "empty last layer" in cb_eval; the vectors of the sandbox, on a
// later llama.cpp commit, with it. Nothing else differs between the two versions.
//
// Built against the public C API of llama.cpp at the pinned commit (llama.h, ggml.h) and linked to the
// engine's own shared libraries, so every activation comes from the binaries that serve the model.
//
// Two modes, one process each (the GPU node allows a single CUDA process):
//
//   acts   For every token list, run one forward pass with no control vector and write the output of
//          every layer (tensor "l_out-<il>") at the LAST token, as float32. Also writes the
//          log-probabilities of the watched token ids at that position.
//   sweep  For every configuration "<layer> <gain>" add gain * v[layer] at that single layer through
//          llama_set_adapter_cvec (the same code path as --control-vector) and write the
//          log-probabilities of the watched token ids at the last position of every token list.
//
// Token lists file: one example per line, "<id> <n> <t1> ... <tn>".
// Vector file (sweep): float32, (n_layer - 1) * n_embd values, layer 1 first (the layout of
// llama_set_adapter_cvec; layer 0 never has a vector).
// Configurations file (sweep): one "<layer> <gain>" per line; gain 0 clears the vector.
// Watch file: token ids separated by white space.

#include "llama.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

struct capture {
    int n_embd = 0;
    int n_layer = 0;
    long bad = 0;
    std::vector<std::vector<float>> last; // per layer, the row of the last token of the last ubatch
    std::vector<long> seen;               // per layer, callbacks in the current forward pass
};

static bool cb_eval(struct ggml_tensor * t, bool ask, void * user_data) {
    auto * c = (capture *) user_data;
    const bool wanted = strncmp(t->name, "l_out-", 6) == 0;
    if (ask) {
        return wanted;
    }
    if (!wanted) {
        return true;
    }
    const int il = atoi(t->name + 6);
    // Empty last layer: a ubatch with no output row leaves the last layer's l_out with 0 rows (the graph keeps
    // only the output rows there, and llama_batch_get_one asks for the last token only, so every ubatch of a
    // list but its last has none). Nothing to read: skipped, not counted as bad.
    if (il == c->n_layer - 1 && t->ne[1] == 0) {
        return true;
    }
    if (il < 0 || il >= c->n_layer || t->type != GGML_TYPE_F32 || t->ne[0] != c->n_embd || t->ne[1] < 1) {
        c->bad++;
        return true;
    }
    const size_t row = (size_t) c->n_embd * sizeof(float);
    ggml_backend_tensor_get(t, c->last[il].data(), (size_t) (t->ne[1] - 1) * row, row);
    c->seen[il]++;
    return true;
}

struct example {
    std::string id;
    std::vector<llama_token> tokens;
};

static std::vector<example> load_examples(const std::string & path) {
    std::vector<example> out;
    std::ifstream in(path);
    if (!in) {
        fprintf(stderr, "cannot open token lists: %s\n", path.c_str());
        exit(2);
    }
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty()) {
            continue;
        }
        std::istringstream ss(line);
        example e;
        long n = -1;
        ss >> e.id >> n;
        long v;
        while (ss >> v) {
            e.tokens.push_back((llama_token) v);
        }
        if (n < 1 || (long) e.tokens.size() != n) {
            fprintf(stderr, "malformed token list for %s: declared %ld, read %zu\n", e.id.c_str(), n, e.tokens.size());
            exit(2);
        }
        out.push_back(std::move(e));
    }
    return out;
}

static std::vector<long> load_longs(const std::string & path) {
    std::vector<long> out;
    if (path.empty()) {
        return out;
    }
    std::ifstream in(path);
    if (!in) {
        fprintf(stderr, "cannot open: %s\n", path.c_str());
        exit(2);
    }
    long v;
    while (in >> v) {
        out.push_back(v);
    }
    return out;
}

// log-softmax values of the watched ids and the arg max, from the logits of the last position
static void read_out(llama_context * ctx, int n_vocab, const std::vector<long> & watch, std::vector<double> & lp, long & top, double & top_lp) {
    const float * logits = llama_get_logits_ith(ctx, -1);
    if (logits == nullptr) {
        fprintf(stderr, "no logits for the last position\n");
        exit(3);
    }
    double mx = logits[0];
    top = 0;
    for (int i = 1; i < n_vocab; i++) {
        if (logits[i] > mx) {
            mx = logits[i];
            top = i;
        }
    }
    double sum = 0.0;
    for (int i = 0; i < n_vocab; i++) {
        sum += std::exp((double) logits[i] - mx);
    }
    const double lse = mx + std::log(sum);
    top_lp = mx - lse;
    lp.clear();
    for (long w : watch) {
        if (w < 0 || w >= n_vocab) {
            fprintf(stderr, "watched token id out of range: %ld\n", w);
            exit(2);
        }
        lp.push_back((double) logits[w] - lse);
    }
}

static bool forward(llama_context * ctx, std::vector<llama_token> & tokens) {
    llama_memory_clear(llama_get_memory(ctx), true);
    return llama_decode(ctx, llama_batch_get_one(tokens.data(), (int32_t) tokens.size())) == 0;
}

// a non-finite value (a broken forward pass under a large vector) is written as null, so that every line stays JSON
static void write_number(FILE * f, double value) {
    if (std::isfinite(value)) {
        fprintf(f, "%.9g", value);
    } else {
        fprintf(f, "null");
    }
}

static void write_line(FILE * f, const char * id, int layer, double gain, long n_tokens, const std::vector<double> & lp, long top, double top_lp) {
    fprintf(f, "{\"id\":\"%s\",\"layer\":%d,\"gain\":%.6g,\"n_tokens\":%ld,\"watch_logprob\":[", id, layer, gain, n_tokens);
    for (size_t i = 0; i < lp.size(); i++) {
        fprintf(f, "%s", i ? "," : "");
        write_number(f, lp[i]);
    }
    fprintf(f, "],\"top\":%ld,\"top_logprob\":", top);
    write_number(f, top_lp);
    fprintf(f, "}\n");
    fflush(f);
}

int main(int argc, char ** argv) {
    std::string mode, model_path, tokens_path, out_prefix, vector_path, configs_path, watch_path;
    int ngl = 999, n_ctx = 8192, n_ubatch = 512, n_threads = 8, fa = 1;
    if (argc >= 2) {
        mode = argv[1];
    }
    for (int i = 2; i + 1 < argc; i += 2) {
        const std::string k = argv[i];
        const char * v = argv[i + 1];
        if (k == "--model") model_path = v;
        else if (k == "--tokens") tokens_path = v;
        else if (k == "--out") out_prefix = v;
        else if (k == "--vector") vector_path = v;
        else if (k == "--configs") configs_path = v;
        else if (k == "--watch") watch_path = v;
        else if (k == "--ngl") ngl = atoi(v);
        else if (k == "--ctx") n_ctx = atoi(v);
        else if (k == "--ubatch") n_ubatch = atoi(v);
        else if (k == "--threads") n_threads = atoi(v);
        else if (k == "--fa") fa = atoi(v);
        else {
            fprintf(stderr, "unknown option: %s\n", k.c_str());
            return 2;
        }
    }
    const bool acts = mode == "acts";
    const bool sweep = mode == "sweep";
    if ((!acts && !sweep) || model_path.empty() || tokens_path.empty() || out_prefix.empty() || (sweep && (vector_path.empty() || configs_path.empty()))) {
        fprintf(stderr,
                "usage: %s acts  --model M --tokens T --out PREFIX [--watch W] [--ngl N --ctx N --ubatch N --threads N --fa 0|1]\n"
                "       %s sweep --model M --tokens T --out PREFIX --vector V --configs C [--watch W] [...]\n",
                argv[0], argv[0]);
        return 2;
    }

    std::vector<example> examples = load_examples(tokens_path);
    const std::vector<long> watch = load_longs(watch_path);
    size_t longest = 0;
    for (const auto & e : examples) {
        longest = e.tokens.size() > longest ? e.tokens.size() : longest;
    }
    if (examples.empty() || (int) longest + 8 > n_ctx) {
        fprintf(stderr, "no examples, or the longest token list (%zu) does not fit the context (%d)\n", longest, n_ctx);
        return 2;
    }

    llama_backend_init();
    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = ngl;
    llama_model * model = llama_model_load_from_file(model_path.c_str(), mparams);
    if (model == nullptr) {
        fprintf(stderr, "model load failed\n");
        return 3;
    }
    const int n_layer = llama_model_n_layer(model);
    const int n_embd = llama_model_n_embd(model);
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));

    capture cap;
    cap.n_embd = n_embd;
    cap.n_layer = n_layer;
    cap.last.assign(n_layer, std::vector<float>(n_embd, 0.0f));
    cap.seen.assign(n_layer, 0);

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = n_ctx;
    cparams.n_batch = n_ctx;
    cparams.n_ubatch = n_ubatch;
    cparams.n_seq_max = 1;
    cparams.n_threads = n_threads;
    cparams.n_threads_batch = n_threads;
    cparams.flash_attn_type = fa ? LLAMA_FLASH_ATTN_TYPE_ENABLED : LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cparams.no_perf = true;
    if (acts) {
        cparams.cb_eval = cb_eval;
        cparams.cb_eval_user_data = &cap;
    }
    llama_context * ctx = llama_init_from_model(model, cparams);
    if (ctx == nullptr) {
        fprintf(stderr, "context creation failed\n");
        return 3;
    }

    char arch[128] = {0};
    llama_model_meta_val_str(model, "general.architecture", arch, sizeof(arch));
    {
        FILE * meta = fopen((out_prefix + ".meta.json").c_str(), "w");
        if (meta == nullptr) {
            fprintf(stderr, "cannot write beside %s\n", out_prefix.c_str());
            return 2;
        }
        fprintf(meta, "{\"mode\":\"%s\",\"architecture\":\"%s\",\"n_layer\":%d,\"n_layer_nextn\":%d,\"n_embd\":%d,\"n_vocab\":%d,\"examples\":%zu,\"longest\":%zu,\"n_ctx\":%d,\"n_ubatch\":%d,\"flash_attn\":%d,\"n_gpu_layers\":%d}\n",
                mode.c_str(), arch, n_layer, llama_model_n_layer_nextn(model), n_embd, n_vocab, examples.size(), longest, n_ctx, n_ubatch, fa, ngl);
        fclose(meta);
    }

    FILE * lines = fopen((out_prefix + ".jsonl").c_str(), "w");
    if (lines == nullptr) {
        return 2;
    }
    std::vector<double> lp;
    long top = 0;
    double top_lp = 0.0;

    if (acts) {
        FILE * bin = fopen((out_prefix + ".f32").c_str(), "wb");
        if (bin == nullptr) {
            return 2;
        }
        const uint32_t header[5] = {0x41504e4du /* "MNPA" */, 1u, (uint32_t) examples.size(), (uint32_t) n_layer, (uint32_t) n_embd};
        fwrite(header, sizeof(uint32_t), 5, bin);
        for (auto & e : examples) {
            for (auto & s : cap.seen) {
                s = 0;
            }
            if (!forward(ctx, e.tokens)) {
                fprintf(stderr, "decode failed for %s\n", e.id.c_str());
                return 4;
            }
            for (int il = 0; il < n_layer; il++) {
                if (cap.seen[il] < 1) {
                    fprintf(stderr, "layer %d produced no l_out tensor for %s\n", il, e.id.c_str());
                    return 5;
                }
                fwrite(cap.last[il].data(), sizeof(float), n_embd, bin);
            }
            read_out(ctx, n_vocab, watch, lp, top, top_lp);
            write_line(lines, e.id.c_str(), 0, 0.0, (long) e.tokens.size(), lp, top, top_lp);
        }
        if (cap.bad != 0) {
            fprintf(stderr, "unexpected l_out tensors: %ld\n", cap.bad);
            return 5;
        }
        fclose(bin);
    } else {
        std::ifstream vin(vector_path, std::ios::binary);
        std::vector<float> v((size_t) (n_layer - 1) * n_embd);
        vin.read((char *) v.data(), (std::streamsize) (v.size() * sizeof(float)));
        if (!vin || vin.gcount() != (std::streamsize) (v.size() * sizeof(float)) || vin.peek() != EOF) {
            fprintf(stderr, "vector file must hold exactly (n_layer - 1) * n_embd float32 values\n");
            return 2;
        }
        std::ifstream cin_(configs_path);
        if (!cin_) {
            return 2;
        }
        int layer;
        double gain;
        std::vector<float> scaled(v.size());
        while (cin_ >> layer >> gain) {
            if (gain == 0.0) {
                if (llama_set_adapter_cvec(ctx, nullptr, 0, n_embd, -1, -1) != 0) {
                    return 6;
                }
            } else {
                if (layer < 1 || layer >= n_layer) {
                    fprintf(stderr, "layer out of range: %d\n", layer);
                    return 2;
                }
                for (size_t i = 0; i < v.size(); i++) {
                    scaled[i] = (float) (gain * (double) v[i]);
                }
                if (llama_set_adapter_cvec(ctx, scaled.data(), scaled.size(), n_embd, layer, layer) != 0) {
                    fprintf(stderr, "control vector rejected at layer %d\n", layer);
                    return 6;
                }
            }
            for (auto & e : examples) {
                if (!forward(ctx, e.tokens)) {
                    fprintf(stderr, "decode failed for %s\n", e.id.c_str());
                    return 4;
                }
                read_out(ctx, n_vocab, watch, lp, top, top_lp);
                write_line(lines, e.id.c_str(), layer, gain, (long) e.tokens.size(), lp, top, top_lp);
            }
        }
    }
    fclose(lines);
    FILE * done = fopen((out_prefix + ".done").c_str(), "w");
    if (done != nullptr) {
        fprintf(done, "ok\n");
        fclose(done);
    }
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
