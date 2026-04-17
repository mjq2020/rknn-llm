// Copyright (c) 2025 by Rockchip Electronics Co., Ltd. All Rights Reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <sys/stat.h>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <csignal>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include "cJSON.h"
#include "rkllm.h"

#ifdef HAS_OPENCV
#include <opencv2/opencv.hpp>
#include "image_enc.h"
#endif

using namespace std;


LLMHandle llmHandle = nullptr;

void exit_handler(int signal)
{
    if (llmHandle != nullptr) {
        cout << "程序即将退出" << endl;
        LLMHandle tmp = llmHandle;
        llmHandle = nullptr;
        rkllm_destroy(tmp);
    }
    exit(signal);
}

// ── Evaluation context passed through rkllm_run userdata ──

struct EvalContext {
    string        response;
    RKLLMPerfStat perf;
    bool          finished;
};

int eval_callback(RKLLMResult *result, void *userdata, LLMCallState state)
{
    EvalContext *ctx = static_cast<EvalContext *>(userdata);
    if (state == RKLLM_RUN_NORMAL) {
        if (result->text)
            ctx->response += result->text;
    } else if (state == RKLLM_RUN_FINISH) {
        ctx->perf     = result->perf;
        ctx->finished = true;
    } else if (state == RKLLM_RUN_ERROR) {
        fprintf(stderr, "[eval_callback] inference error\n");
        ctx->finished = true;
    }
    return 0;
}

// ── Dataset types ──

struct DatasetSample {
    string image_path;
    string image;
    string input;
    string target;

    bool has_image() const { return !image.empty(); }
};

struct SampleResult {
    int    index;
    string image;
    string predicted;
    string target;
    bool   correct;
    string response;
    double vision_encode_ms;
    float  prefill_time_ms;
    int    prefill_tokens;
    float  generate_time_ms;
    int    generate_tokens;
    float  tokens_per_sec;
    float  memory_mb;
};

// ── Image preprocessing (same as main.cpp) ──

#ifdef HAS_OPENCV
static cv::Mat expand2square(const cv::Mat &img, const cv::Scalar &background_color)
{
    int width  = img.cols;
    int height = img.rows;
    if (width == height)
        return img.clone();

    int size = std::max(width, height);
    cv::Mat result(size, size, img.type(), background_color);

    int x_offset = (size - width)  / 2;
    int y_offset = (size - height) / 2;
    cv::Rect roi(x_offset, y_offset, width, height);
    img.copyTo(result(roi));
    return result;
}
#endif

// ── Detect multiple-choice target (single letter A–D) ──

static bool is_mc_target(const string &target)
{
    if (target.size() != 1) return false;
    char c = (char)toupper((unsigned char)target[0]);
    return c >= 'A' && c <= 'D';
}

// ── Check if response contains the target answer ──
//
// For numeric targets: scan the response for every standalone number token
// and compare numerically (so "18" == "18.0", "1,234" == "1234").
// A "standalone" token must not be adjacent to another digit or ASCII letter,
// preventing "180" from matching target "18".
//
// For non-numeric targets: check if the target string appears verbatim
// (case-insensitive, ignoring spaces) inside the response.
//
// out_predicted is set to the matched token on success, or "" on failure.

static bool response_contains_answer(const string &response, const string &target,
                                     string &out_predicted)
{
    out_predicted = "";
    if (target.empty() || response.empty()) return false;

    // ── Numeric path ──
    // Strip commas from target so "1,234" → "1234" before strtod.
    string target_stripped;
    for (size_t k = 0; k < target.size(); k++)
        if (target[k] != ',') target_stripped += target[k];

    char *tend;
    double target_val = strtod(target_stripped.c_str(), &tend);
    bool target_is_numeric = (tend != target_stripped.c_str() && *tend == '\0');

    if (target_is_numeric) {
        const string &s = response;
        size_t i = 0;
        while (i < s.size()) {
            // Optional leading minus
            bool neg  = (s[i] == '-');
            size_t start = i;
            size_t j  = neg ? i + 1 : i;

            if (j >= s.size() || !isdigit((unsigned char)s[j])) { i++; continue; }

            // Left boundary: must not follow a digit or ASCII letter
            if (start > 0 && (isdigit((unsigned char)s[start - 1]) ||
                               isalpha((unsigned char)s[start - 1]))) { i++; continue; }

            // Consume integer part
            while (j < s.size() && isdigit((unsigned char)s[j])) j++;
            // Optional decimal part
            if (j < s.size() && s[j] == '.') {
                size_t tmp = j + 1;
                while (tmp < s.size() && isdigit((unsigned char)s[tmp])) tmp++;
                if (tmp > j + 1) j = tmp;  // accept only if digits follow the dot
            }

            // Right boundary: must not precede a digit or ASCII letter
            if (j < s.size() && (isdigit((unsigned char)s[j]) ||
                                  isalpha((unsigned char)s[j]))) { i = j; continue; }

            // Build token (strip commas for strtod)
            string tok_raw = s.substr(start, j - start);
            string tok;
            for (size_t k = 0; k < tok_raw.size(); k++)
                if (tok_raw[k] != ',') tok += tok_raw[k];

            char *ne;
            double val = strtod(tok.c_str(), &ne);
            if (ne != tok.c_str() && *ne == '\0' && fabs(val - target_val) < 1e-9) {
                out_predicted = tok_raw;
                return true;
            }
            i = j;
        }
        return false;
    }

    // ── Non-numeric path: case-insensitive substring match ──
    string lower_resp = response, lower_tgt = target;
    for (size_t k = 0; k < lower_resp.size(); k++)
        lower_resp[k] = (char)tolower((unsigned char)lower_resp[k]);
    for (size_t k = 0; k < lower_tgt.size();  k++)
        lower_tgt[k]  = (char)tolower((unsigned char)lower_tgt[k]);
    if (lower_resp.find(lower_tgt) != string::npos) {
        out_predicted = target;
        return true;
    }
    return false;
}

// ── Parse datasets.json ──
// Multimodal format:
//   [{"image": "1.jpg", "input": "Question ...", "target": "D"}, ...]
// Text-only format:
//   [{"input": "Question ...", "target": "A"}, ...]
// Mixed format (both types in one file) is also supported.

static vector<DatasetSample> parse_dataset(const char *json_path)
{
    vector<DatasetSample> samples;

    ifstream ifs(json_path);
    if (!ifs.is_open()) {
        fprintf(stderr, "Cannot open dataset file: %s\n", json_path);
        return samples;
    }
    string content((istreambuf_iterator<char>(ifs)),
                    istreambuf_iterator<char>());
    ifs.close();

    cJSON *root = cJSON_Parse(content.c_str());
    if (!root || !cJSON_IsArray(root)) {
        fprintf(stderr, "Invalid JSON format in %s\n", json_path);
        if (root) cJSON_Delete(root);
        return samples;
    }

    int n = cJSON_GetArraySize(root);
    samples.reserve(n);
    for (int i = 0; i < n; i++) {
        cJSON *item = cJSON_GetArrayItem(root, i);
        DatasetSample s;
        cJSON *v;
        v = cJSON_GetObjectItem(item, "image_path");
        if (v && cJSON_IsString(v)) s.image_path = v->valuestring;
        v = cJSON_GetObjectItem(item, "image");
        if (v && cJSON_IsString(v)) s.image = v->valuestring;
        v = cJSON_GetObjectItem(item, "input");
        if (v && cJSON_IsString(v)) s.input = v->valuestring;
        v = cJSON_GetObjectItem(item, "target");
        if (v && cJSON_IsString(v)) s.target = v->valuestring;
        samples.push_back(s);
    }
    cJSON_Delete(root);
    return samples;
}

// ── Embed-cache helpers ──
// Encoder dimensions shared by all samples from the same model.
// Persisted to <embed_cache_dir>/meta.bin so Phase 2 can run without the
// encoder being loaded.

struct EmbedMeta {
    size_t image_width;
    size_t image_height;
    size_t n_image_tokens;
    size_t image_embed_len;
    size_t n_embed_output;
    size_t total_floats() const { return n_image_tokens * image_embed_len * n_embed_output; }
};

static bool file_exists(const string &path)
{
    return access(path.c_str(), F_OK) == 0;
}

// Create directory and all missing parents (best-effort).
static void mkdir_p(const char *path)
{
    char buf[4096];
    snprintf(buf, sizeof(buf), "%s", path);
    for (char *p = buf + 1; *p; p++) {
        if (*p == '/') {
            *p = '\0';
            mkdir(buf, 0755);
            *p = '/';
        }
    }
    mkdir(buf, 0755);
}

// "foo/bar/241.jpg" → "241"
static string base_stem(const string &name)
{
    size_t slash = name.rfind('/');
    size_t start = (slash == string::npos) ? 0 : slash + 1;
    string base  = name.substr(start);
    size_t dot   = base.rfind('.');
    if (dot != string::npos) base = base.substr(0, dot);
    return base;
}

static string embed_cache_path(const string &dir, const string &image_name)
{
    return dir + "/" + base_stem(image_name) + ".bin";
}

static string meta_cache_path(const string &dir)
{
    return dir + "/meta.bin";
}

// meta.bin layout: 5 × uint64_t  [width, height, n_tokens, embed_len, n_output]
static bool save_meta(const char *path, const EmbedMeta &m)
{
    FILE *f = fopen(path, "wb");
    if (!f) return false;
    uint64_t v[5] = {(uint64_t)m.image_width, (uint64_t)m.image_height,
                     (uint64_t)m.n_image_tokens, (uint64_t)m.image_embed_len,
                     (uint64_t)m.n_embed_output};
    bool ok = (fwrite(v, sizeof(v), 1, f) == 1);
    fclose(f);
    return ok;
}

static bool load_meta(const char *path, EmbedMeta &m)
{
    FILE *f = fopen(path, "rb");
    if (!f) return false;
    uint64_t v[5] = {};
    bool ok = (fread(v, sizeof(v), 1, f) == 1);
    fclose(f);
    if (!ok) return false;
    m.image_width     = (size_t)v[0];
    m.image_height    = (size_t)v[1];
    m.n_image_tokens  = (size_t)v[2];
    m.image_embed_len = (size_t)v[3];
    m.n_embed_output  = (size_t)v[4];
    return true;
}

// embed .bin layout: uint64_t n_floats, then n_floats × float32
static bool save_embed(const char *path, const float *data, size_t n)
{
    FILE *f = fopen(path, "wb");
    if (!f) return false;
    uint64_t count = (uint64_t)n;
    bool ok = (fwrite(&count, sizeof(count), 1, f) == 1) &&
              (fwrite(data, sizeof(float), n, f) == n);
    fclose(f);
    return ok;
}

static bool load_embed(const char *path, vector<float> &data, size_t expected_n)
{
    FILE *f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "Cannot open embed file: %s\n", path);
        return false;
    }
    uint64_t count = 0;
    if (fread(&count, sizeof(count), 1, f) != 1) { fclose(f); return false; }
    if (count != (uint64_t)expected_n) {
        fprintf(stderr, "Embed size mismatch in %s: expected %zu got %llu\n",
                path, expected_n, (unsigned long long)count);
        fclose(f);
        return false;
    }
    data.resize((size_t)count);
    bool ok = (fread(data.data(), sizeof(float), (size_t)count, f) == (size_t)count);
    fclose(f);
    if (!ok) data.clear();
    return ok;
}

// ── Extract answer letter from model response ──
// Handles formats: "B", "B.", "The answer is B", "answer: B", etc.

static char extract_answer(const string &response)
{
    string upper = response;
    for (size_t i = 0; i < upper.size(); i++)
        upper[i] = (char)toupper((unsigned char)upper[i]);

    const char *patterns[] = {"ANSWER IS: ", "ANSWER IS ", "ANSWER: "};
    for (size_t p = 0; p < 3; p++) {
        size_t pos = upper.find(patterns[p]);
        if (pos != string::npos) {
            pos += strlen(patterns[p]);
            while (pos < upper.size() && upper[pos] == ' ') pos++;
            if (pos < upper.size() && upper[pos] >= 'A' && upper[pos] <= 'Z')
                return upper[pos];
        }
    }

    size_t start = 0;
    while (start < upper.size() && (upper[start] == ' ' || upper[start] == '\n'))
        start++;
    if (start < upper.size() && upper[start] >= 'A' && upper[start] <= 'Z') {
        char next = (start + 1 < upper.size()) ? upper[start + 1] : '\0';
        if (next == '\0' || next == '.' || next == ')' || next == ' ' ||
            next == '\n' || next == ',' || next == ':')
            return upper[start];
    }

    for (size_t i = 0; i < upper.size(); i++) {
        if (upper[i] >= 'A' && upper[i] <= 'D') {
            bool prev_alpha = (i > 0 && isalpha((unsigned char)upper[i - 1]));
            bool next_alpha = (i + 1 < upper.size() && isalpha((unsigned char)upper[i + 1]));
            if (!prev_alpha && !next_alpha)
                return upper[i];
        }
    }

    return '?';
}

// ── Write evaluation results to JSON ──

static void write_results_json(const char *path,
                               const vector<SampleResult> &results,
                               int total, int correct,
                               bool has_vision,
                               double avg_vision_ms,
                               double avg_prefill_ms,
                               double avg_tokens_per_sec,
                               double avg_memory_mb)
{
    cJSON *root    = cJSON_CreateObject();
    cJSON *summary = cJSON_CreateObject();
    cJSON_AddStringToObject(summary, "mode", has_vision ? "multimodal" : "text-only");
    cJSON_AddNumberToObject(summary, "total",               total);
    cJSON_AddNumberToObject(summary, "correct",             correct);
    cJSON_AddNumberToObject(summary, "accuracy",            total > 0 ? (double)correct / total : 0.0);
    if (has_vision)
        cJSON_AddNumberToObject(summary, "avg_vision_encode_ms", avg_vision_ms);
    cJSON_AddNumberToObject(summary, "avg_prefill_time_ms",  avg_prefill_ms);
    cJSON_AddNumberToObject(summary, "avg_tokens_per_sec",   avg_tokens_per_sec);
    cJSON_AddNumberToObject(summary, "avg_memory_mb",        avg_memory_mb);
    cJSON_AddItemToObject(root, "summary", summary);

    cJSON *details = cJSON_CreateArray();
    for (size_t i = 0; i < results.size(); i++) {
        const SampleResult &r = results[i];
        cJSON *item = cJSON_CreateObject();
        cJSON_AddNumberToObject(item, "index",            r.index);
        if (!r.image.empty())
            cJSON_AddStringToObject(item, "image",        r.image.c_str());
        cJSON_AddStringToObject(item, "predicted",        r.predicted.c_str());
        cJSON_AddStringToObject(item, "target",           r.target.c_str());
        cJSON_AddBoolToObject(item,   "correct",          r.correct);
        cJSON_AddStringToObject(item, "response",         r.response.c_str());
        if (r.vision_encode_ms > 0)
            cJSON_AddNumberToObject(item, "vision_encode_ms", r.vision_encode_ms);
        cJSON_AddNumberToObject(item, "prefill_time_ms",  r.prefill_time_ms);
        cJSON_AddNumberToObject(item, "prefill_tokens",   r.prefill_tokens);
        cJSON_AddNumberToObject(item, "generate_time_ms", r.generate_time_ms);
        cJSON_AddNumberToObject(item, "generate_tokens",  r.generate_tokens);
        cJSON_AddNumberToObject(item, "tokens_per_sec",   r.tokens_per_sec);
        cJSON_AddNumberToObject(item, "memory_mb",        r.memory_mb);
        cJSON_AddItemToArray(details, item);
    }
    cJSON_AddItemToObject(root, "details", details);

    char *json_str = cJSON_Print(root);
    FILE *fp = fopen(path, "w");
    if (fp) {
        fputs(json_str, fp);
        fclose(fp);
    } else {
        fprintf(stderr, "Cannot write results to %s\n", path);
    }
    free(json_str);
    cJSON_Delete(root);
}

// ── Main ──

static void print_usage(const char *prog)
{
    fprintf(stderr,
        "Usage: %s <dataset_json> <image_base_dir> <encoder_model> <llm_model>\n"
        "          <max_new_tokens> <max_context_len> <rknn_core_num>\n"
        "          [img_start] [img_end] [img_content] [output_json] [embed_cache_dir]\n"
        "\n"
        "  dataset_json    : path to datasets.json\n"
        "  image_base_dir  : directory containing images (use \"none\" for text-only)\n"
        "  encoder_model   : path to RKNN vision encoder (use \"none\" for text-only or\n"
        "                    when all embeddings are already cached)\n"
        "  llm_model       : path to the RKLLM language model\n"
        "  max_new_tokens  : max tokens to generate per sample\n"
        "  max_context_len : max context window length\n"
        "  rknn_core_num   : NPU core count (1/2/3, ignored in text-only mode)\n"
        "  img_start       : image start token  (default: <|vision_start|>)\n"
        "  img_end         : image end token    (default: <|vision_end|>)\n"
        "  img_content     : image pad token    (default: <|image_pad|>)\n"
        "  output_json     : output results file (default: eval_results.json)\n"
        "  embed_cache_dir : directory to cache image embeddings on disk (default: none)\n"
        "                    Embeddings are saved as <index>.bin after first encoding.\n"
        "                    On subsequent runs with the same dir, cached files are\n"
        "                    loaded directly and the encoder can be set to \"none\".\n"
        "\n"
        "Multimodal evaluation (first run, save embeddings to ./embeds/):\n"
        "  %s dataset.json ./images model.rknn model.rkllm 256 4096 3 \\\n"
        "          '<|vision_start|>' '<|vision_end|>' '<|image_pad|>' results.json ./embeds\n"
        "\n"
        "Multimodal evaluation (re-run using cached embeddings, no encoder needed):\n"
        "  %s dataset.json none none model.rkllm 256 4096 3 \\\n"
        "          '<|vision_start|>' '<|vision_end|>' '<|image_pad|>' results.json ./embeds\n"
        "\n"
        "Text-only evaluation:\n"
        "  %s dataset.json none none model.rkllm 256 4096 1\n",
        prog, prog, prog, prog);
}

int main(int argc, char **argv)
{
    setbuf(stdout, NULL);
    setbuf(stderr, NULL);
    
    if (argc < 8) {
        print_usage(argv[0]);
        return 1;
    }

    signal(SIGINT, exit_handler);

    const char *dataset_json   = argv[1];
    const char *image_base_dir = argv[2];
    const char *encoder_model  = argv[3];
    const char *llm_model      = argv[4];
    int max_new_tokens         = atoi(argv[5]);
    int max_context_len        = atoi(argv[6]);
    int core_num               = atoi(argv[7]);

    const char *img_start      = (argc > 8)  ? argv[8]  : "<|vision_start|>";
    const char *img_end        = (argc > 9)  ? argv[9]  : "<|vision_end|>";
    const char *img_content    = (argc > 10) ? argv[10] : "<|image_pad|>";
    const char *output_json    = (argc > 11) ? argv[11] : "eval_results.json";
    const char *embed_cache_dir = (argc > 12) ? argv[12] : "none";

    bool use_embed_cache = (strcmp(embed_cache_dir, "none") != 0);
    bool has_encoder     = (strcmp(encoder_model, "none") != 0 &&
                            strcmp(image_base_dir, "none") != 0);
    // has_vision is true if we have an encoder OR a pre-built embed cache
    bool has_vision      = has_encoder || use_embed_cache;

    printf("Mode: %s\n", has_vision ? "multimodal" : "text-only");

    // ── Parse dataset ──
    vector<DatasetSample> samples = parse_dataset(dataset_json);
    if (samples.empty()) {
        fprintf(stderr, "No samples loaded from %s\n", dataset_json);
        return 1;
    }
    int num_samples = (int)samples.size();
    printf("Loaded %d samples from %s\n", num_samples, dataset_json);

    int multimodal_count = 0;
    int textonly_count   = 0;
    for (int i = 0; i < num_samples; i++) {
        if (samples[i].has_image()) multimodal_count++;
        else                        textonly_count++;
    }
    printf("  multimodal samples: %d, text-only samples: %d\n",
           multimodal_count, textonly_count);

    if (multimodal_count > 0 && !has_vision) {
        fprintf(stderr,
            "Warning: dataset contains %d samples with images but neither "
            "encoder nor embed cache is configured. These samples will run "
            "as text-only (image ignored).\n", multimodal_count);
    }

    // ──────────────────────────────────────────────────────────
    //  Phase 1: Vision encoding / embed cache
    //
    //  Strategy:
    //   - Each image's embedding is written to <embed_cache_dir>/<stem>.bin
    //     immediately after encoding, then freed from memory.
    //   - On subsequent runs the cached .bin files are detected here and
    //     the encoder is skipped entirely for those samples.
    //   - When all embeddings are cached the encoder does not need to be
    //     loaded at all (set encoder_model to "none").
    //   - When embed_cache_dir is "none" the original in-memory path is
    //     used (all embeddings kept in all_embeds[] until Phase 2).
    // ──────────────────────────────────────────────────────────
    double enc_load_ms = 0;
    EmbedMeta embed_meta = {};

    // In-memory storage used only when embed cache is disabled.
    vector<vector<float>> all_embeds;
    if (!use_embed_cache)
        all_embeds.resize(num_samples);

    vector<double> vision_times(num_samples, 0.0);
    vector<bool>   vision_ok(num_samples, false);

#ifdef HAS_OPENCV
    if (has_vision && multimodal_count > 0) {

        // ── Step 1: check which samples already have a cached embed ──
        int cached_count  = 0;
        int missing_count = 0;
        if (use_embed_cache) {
            string meta_file = meta_cache_path(embed_cache_dir);
            if (load_meta(meta_file.c_str(), embed_meta)) {
                for (int i = 0; i < num_samples; i++) {
                    if (!samples[i].has_image()) continue;
                    string ep = embed_cache_path(embed_cache_dir, samples[i].image);
                    if (file_exists(ep)) {
                        vision_ok[i] = true;
                        cached_count++;
                    } else {
                        missing_count++;
                    }
                }
                printf("Embed cache: %d cached, %d missing\n", cached_count, missing_count);
            } else {
                missing_count = multimodal_count;
                printf("Embed cache: no meta found, will encode all %d images\n", missing_count);
            }
        }

        // ── Step 2: run encoder for missing samples ──
        bool need_encoder = !use_embed_cache || (missing_count > 0);
        if (need_encoder) {
            if (!has_encoder) {
                fprintf(stderr,
                    "Error: %d image(s) have no cached embed but encoder_model is \"none\".\n"
                    "       Provide the encoder path or supply a complete embed cache.\n",
                    missing_count);
                return 1;
            }

            rknn_app_context_t rknn_app_ctx;
            memset(&rknn_app_ctx, 0, sizeof(rknn_app_context_t));

            auto t0 = chrono::high_resolution_clock::now();
            int ret = init_imgenc(encoder_model, &rknn_app_ctx, core_num);
            auto t1 = chrono::high_resolution_clock::now();
            if (ret != 0) {
                fprintf(stderr, "init_imgenc failed (ret=%d) model=%s\n", ret, encoder_model);
                return 1;
            }
            enc_load_ms = chrono::duration_cast<chrono::microseconds>(t1 - t0).count() / 1000.0;
            printf("Vision encoder loaded in %.2f ms\n", enc_load_ms);

            embed_meta.image_width     = rknn_app_ctx.model_width;
            embed_meta.image_height    = rknn_app_ctx.model_height;
            embed_meta.n_image_tokens  = rknn_app_ctx.model_image_token;
            embed_meta.image_embed_len = rknn_app_ctx.model_embed_size;
            embed_meta.n_embed_output  = rknn_app_ctx.io_num.n_output;
            size_t embed_total_len     = embed_meta.total_floats();

            printf("Vision encoder: input %zux%zu, tokens=%zu, embed=%zu, outputs=%zu\n",
                   embed_meta.image_width, embed_meta.image_height,
                   embed_meta.n_image_tokens, embed_meta.image_embed_len,
                   embed_meta.n_embed_output);

            // Persist meta so later runs can read dimensions without the encoder.
            if (use_embed_cache) {
                mkdir_p(embed_cache_dir);
                string meta_file = meta_cache_path(embed_cache_dir);
                if (!save_meta(meta_file.c_str(), embed_meta))
                    fprintf(stderr, "Warning: could not save embed meta to %s\n", meta_file.c_str());
            }

            cv::Scalar bg_color(127.5, 127.5, 127.5);

            for (int i = 0; i < num_samples; i++) {
                if (!samples[i].has_image()) continue;
                if (vision_ok[i]) continue;  // already cached

                string img_path = string(image_base_dir) + "/" + samples[i].image;
                cv::Mat img = cv::imread(img_path);
                if (img.empty()) {
                    fprintf(stderr, "[%d/%d] Cannot load image: %s\n",
                            i + 1, num_samples, img_path.c_str());
                    continue;
                }
                cv::cvtColor(img, img, cv::COLOR_BGR2RGB);
                cv::Mat square_img = expand2square(img, bg_color);
                cv::Mat resized;
                cv::resize(square_img, resized,
                           cv::Size((int)embed_meta.image_width, (int)embed_meta.image_height),
                           0, 0, cv::INTER_LINEAR);

                vector<float> embed(embed_total_len, 0.0f);

                t0  = chrono::high_resolution_clock::now();
                ret = run_imgenc(&rknn_app_ctx, resized.data, embed.data());
                t1  = chrono::high_resolution_clock::now();

                if (ret != 0) {
                    fprintf(stderr, "[%d/%d] run_imgenc failed (ret=%d) image=%s\n",
                            i + 1, num_samples, ret, img_path.c_str());
                    continue;
                }

                vision_times[i] = chrono::duration_cast<chrono::microseconds>(t1 - t0).count() / 1000.0;
                vision_ok[i]    = true;

                if (use_embed_cache) {
                    // Save to disk and discard from memory immediately.
                    string ep = embed_cache_path(embed_cache_dir, samples[i].image);
                    if (!save_embed(ep.c_str(), embed.data(), embed.size()))
                        fprintf(stderr, "Warning: could not save embed to %s\n", ep.c_str());
                    printf("[%d/%d] Encoded + cached %s in %.2f ms\n",
                           i + 1, num_samples, samples[i].image.c_str(), vision_times[i]);
                } else {
                    // Keep in memory for Phase 2.
                    all_embeds[i] = std::move(embed);
                    printf("[%d/%d] Encoded %s in %.2f ms\n",
                           i + 1, num_samples, samples[i].image.c_str(), vision_times[i]);
                }
            }

            release_imgenc(&rknn_app_ctx);
            printf("Vision encoder released.\n\n");
        } else {
            printf("All embeddings loaded from cache, encoder skipped.\n\n");
        }

    } else {
        printf("Vision encoding skipped (text-only mode).\n\n");
    }
#else
    if (has_vision && !use_embed_cache) {
        fprintf(stderr,
            "Error: built without OpenCV/image_enc support. "
            "Use embed_cache_dir with pre-built embeddings, or set encoder_model "
            "to \"none\" for text-only evaluation.\n");
        return 1;
    }
    if (use_embed_cache && multimodal_count > 0) {
        // No encoder available but cache may exist — load meta and mark cached files.
        string meta_file = meta_cache_path(embed_cache_dir);
        if (!load_meta(meta_file.c_str(), embed_meta)) {
            fprintf(stderr, "Error: no OpenCV support and embed cache meta not found: %s\n",
                    meta_file.c_str());
            return 1;
        }
        for (int i = 0; i < num_samples; i++) {
            if (!samples[i].has_image()) continue;
            string ep = embed_cache_path(embed_cache_dir, samples[i].image);
            if (file_exists(ep))
                vision_ok[i] = true;
            else
                fprintf(stderr, "Warning: embed not found for %s\n", samples[i].image.c_str());
        }
        printf("Vision encoding not available (text-only build), using embed cache.\n\n");
    } else {
        printf("Vision encoding not available (text-only build).\n\n");
    }
#endif

    // ──────────────────────────────────────────────────────────
    //  Phase 2: LLM inference
    //  Encoder dimensions come from embed_meta (populated in Phase 1
    //  from either rknn_app_ctx or meta.bin).
    // ──────────────────────────────────────────────────────────
    size_t n_image_tokens  = embed_meta.n_image_tokens;
    size_t image_height    = embed_meta.image_height;
    size_t image_width     = embed_meta.image_width;
    size_t embed_total_len = embed_meta.total_floats();

    RKLLMParam param        = rkllm_createDefaultParam();
    param.model_path        = llm_model;
    param.top_k             = 1;
    param.max_new_tokens    = max_new_tokens;
    param.max_context_len   = max_context_len;
    param.skip_special_token = true;
    param.extend_param.embed_flash = 1;

    if (has_vision) {
        param.img_start   = img_start;
        param.img_end     = img_end;
        param.img_content = img_content;
        param.extend_param.base_domain_id = 0;
    } else {
        param.extend_param.base_domain_id = 1;
    }

    auto t0 = chrono::high_resolution_clock::now();
    int ret = rkllm_init(&llmHandle, &param, eval_callback);
    auto t1 = chrono::high_resolution_clock::now();
    if (ret != 0) {
        fprintf(stderr, "rkllm_init failed (ret=%d)\n", ret);
        return 1;
    }
    double llm_load_ms = chrono::duration_cast<chrono::microseconds>(t1 - t0).count() / 1000.0;
    printf("LLM loaded in %.2f ms\n\n", llm_load_ms);

    RKLLMInferParam infer_params;
    memset(&infer_params, 0, sizeof(RKLLMInferParam));
    infer_params.mode         = RKLLM_INFER_GENERATE;
    infer_params.keep_history = 0;

    vector<SampleResult> results;
    results.reserve(num_samples);
    int correct_count       = 0;
    int evaluated           = 0;
    int vision_eval_count   = 0;

    double sum_vision_ms  = 0;
    double sum_prefill_ms = 0;
    double sum_tps        = 0;
    double sum_memory_mb  = 0;

    for (int i = 0; i < num_samples; i++) {
        bool use_multimodal = (has_vision && vision_ok[i]);

        // Load this sample's embedding (one at a time to bound memory usage).
        // The vector is freed automatically at the end of this loop iteration.
        vector<float> embed;
        if (use_multimodal) {
            if (use_embed_cache) {
                string ep = embed_cache_path(embed_cache_dir, samples[i].image);
                if (!load_embed(ep.c_str(), embed, embed_total_len)) {
                    fprintf(stderr, "[%d/%d] %s | SKIPPED (embed load failed)\n",
                            i + 1, num_samples, samples[i].image.c_str());
                    continue;
                }
            } else {
                embed = all_embeds[i];
            }
        }

        RKLLMInput rkllm_input;
        memset(&rkllm_input, 0, sizeof(RKLLMInput));

        string prompt;
        if (use_multimodal) {
            prompt = "<image>" + samples[i].input;
            rkllm_input.input_type                      = RKLLM_INPUT_MULTIMODAL;
            rkllm_input.role                            = "user";
            rkllm_input.multimodal_input.prompt         = const_cast<char *>(prompt.c_str());
            rkllm_input.multimodal_input.image_embed    = embed.data();
            rkllm_input.multimodal_input.n_image_tokens = n_image_tokens;
            rkllm_input.multimodal_input.n_image        = 1;
            rkllm_input.multimodal_input.image_height   = image_height;
            rkllm_input.multimodal_input.image_width    = image_width;
        } else {
            if (has_vision && samples[i].has_image() && !vision_ok[i]) {
                printf("[%d/%d] %s | SKIPPED (vision encoding failed)\n",
                       i + 1, num_samples, samples[i].image.c_str());
                continue;
            }
            prompt = samples[i].input;
            rkllm_input.input_type   = RKLLM_INPUT_PROMPT;
            rkllm_input.role         = "user";
            rkllm_input.prompt_input = const_cast<char *>(prompt.c_str());
        }

        EvalContext ctx;
        ctx.response.clear();
        memset(&ctx.perf, 0, sizeof(RKLLMPerfStat));
        ctx.finished = false;

        rkllm_run(llmHandle, &rkllm_input, &infer_params, &ctx);

        float tps = 0;
        if (ctx.perf.generate_time_ms > 0 && ctx.perf.generate_tokens > 0)
            tps = ctx.perf.generate_tokens / (ctx.perf.generate_time_ms / 1000.0f);

        string predicted;
        bool is_correct;
        if (is_mc_target(samples[i].target)) {
            // Multiple-choice: extract letter A–D using the existing heuristic.
            char pred_char = extract_answer(ctx.response);
            predicted = string(1, pred_char);
            string target_upper(1, (char)toupper((unsigned char)samples[i].target[0]));
            is_correct = (predicted == target_upper);
        } else {
            // Open-ended: scan the full response for the target number/string.
            // No fixed "Answer:" prefix required — any occurrence counts.
            is_correct = response_contains_answer(ctx.response, samples[i].target,
                                                  predicted);
            if (predicted.empty()) predicted = "?";
        }
        if (is_correct) correct_count++;
        evaluated++;

        SampleResult sr;
        sr.index            = i;
        sr.image            = samples[i].image;
        sr.predicted        = predicted;
        sr.target           = samples[i].target;
        sr.correct          = is_correct;
        sr.response         = ctx.response;
        sr.vision_encode_ms = use_multimodal ? vision_times[i] : 0;
        sr.prefill_time_ms  = ctx.perf.prefill_time_ms;
        sr.prefill_tokens   = ctx.perf.prefill_tokens;
        sr.generate_time_ms = ctx.perf.generate_time_ms;
        sr.generate_tokens  = ctx.perf.generate_tokens;
        sr.tokens_per_sec   = tps;
        sr.memory_mb        = ctx.perf.memory_usage_mb;
        results.push_back(sr);

        if (use_multimodal) {
            sum_vision_ms += vision_times[i];
            vision_eval_count++;
        }
        sum_prefill_ms += ctx.perf.prefill_time_ms;
        sum_tps        += tps;
        sum_memory_mb  += ctx.perf.memory_usage_mb;

        if (use_multimodal) {
            printf("[%d/%d] %s | Predicted: %s | Target: %s | %s | "
                   "Vision: %.1fms | TTFT: %.1fms | %.1f tok/s\n",
                   i + 1, num_samples,
                   samples[i].image.c_str(),
                   predicted.c_str(),
                   samples[i].target.c_str(),
                   is_correct ? "CORRECT" : "WRONG",
                   vision_times[i],
                   ctx.perf.prefill_time_ms,
                   tps);
        } else {
            printf("[%d/%d] text | Predicted: %s | Target: %s | %s | "
                   "TTFT: %.1fms | %.1f tok/s\n",
                   i + 1, num_samples,
                   predicted.c_str(),
                   samples[i].target.c_str(),
                   is_correct ? "CORRECT" : "WRONG",
                   ctx.perf.prefill_time_ms,
                   tps);
        }

        rkllm_clear_kv_cache(llmHandle, 0, nullptr, nullptr);
    }

    // ── Summary ──
    printf("\n========== Evaluation Summary ==========\n");
    printf("Mode          : %s\n", has_vision ? "multimodal" : "text-only");
    printf("Total samples : %d\n", evaluated);
    printf("Correct       : %d / %d\n", correct_count, evaluated);
    printf("Accuracy      : %.2f%%\n",
           evaluated > 0 ? 100.0 * correct_count / evaluated : 0.0);

    double avg_vision_ms  = vision_eval_count > 0 ? sum_vision_ms / vision_eval_count : 0;
    double avg_prefill_ms = evaluated > 0 ? sum_prefill_ms / evaluated : 0;
    double avg_tps        = evaluated > 0 ? sum_tps        / evaluated : 0;
    double avg_memory_mb  = evaluated > 0 ? sum_memory_mb  / evaluated : 0;

    if (has_vision && vision_eval_count > 0) {
        printf("Avg Vision Enc: %.2f ms\n", avg_vision_ms);
        printf("Encoder load  : %.2f ms\n", enc_load_ms);
    }
    printf("Avg TTFT      : %.2f ms\n", avg_prefill_ms);
    printf("Avg Tokens/s  : %.2f\n",    avg_tps);
    printf("Avg Memory    : %.2f MB\n",  avg_memory_mb);
    printf("LLM load      : %.2f ms\n", llm_load_ms);
    printf("========================================\n");

    write_results_json(output_json, results,
                       evaluated, correct_count, has_vision,
                       avg_vision_ms, avg_prefill_ms, avg_tps, avg_memory_mb);
    printf("Results saved to: %s\n", output_json);

    rkllm_destroy(llmHandle);
    llmHandle = nullptr;
    return 0;
}
