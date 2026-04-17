#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <chrono>
#include <csignal>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include <opencv2/opencv.hpp>

#include "image_enc.h"
#include "rkllm.h"

using namespace std;

namespace {

LLMHandle g_llm_handle = nullptr;
rknn_app_context_t g_imgenc_ctx = {};
bool g_imgenc_initialized = false;

using Clock = std::chrono::steady_clock;
using TimePoint = std::chrono::time_point<Clock>;

struct BenchmarkContext {
    bool finished = false;
    bool has_error = false;
    bool first_token_seen = false;
    int callback_chunks = 0;
    std::string response;
    RKLLMPerfStat perf = {};
    TimePoint run_start;
    TimePoint first_token_time;
    TimePoint finish_time;
};

double elapsed_ms(const TimePoint &start, const TimePoint &end)
{
    return std::chrono::duration_cast<std::chrono::microseconds>(end - start).count() / 1000.0;
}

void exit_handler(int signal)
{
    if (g_imgenc_initialized) {
        release_imgenc(&g_imgenc_ctx);
        memset(&g_imgenc_ctx, 0, sizeof(g_imgenc_ctx));
        g_imgenc_initialized = false;
    }
    if (g_llm_handle != nullptr) {
        LLMHandle tmp = g_llm_handle;
        g_llm_handle = nullptr;
        rkllm_destroy(tmp);
    }
    exit(signal);
}

int benchmark_callback(RKLLMResult *result, void *userdata, LLMCallState state)
{
    BenchmarkContext *ctx = static_cast<BenchmarkContext *>(userdata);
    if (ctx == nullptr) {
        return 0;
    }

    if (state == RKLLM_RUN_NORMAL) {
        if (!ctx->first_token_seen) {
            ctx->first_token_seen = true;
            ctx->first_token_time = Clock::now();
        }
        ctx->callback_chunks++;
        if (result != nullptr && result->text != nullptr) {
            ctx->response += result->text;
        }
    } else if (state == RKLLM_RUN_FINISH) {
        ctx->finished = true;
        ctx->finish_time = Clock::now();
        if (result != nullptr) {
            ctx->perf = result->perf;
        }
    } else if (state == RKLLM_RUN_ERROR) {
        ctx->finished = true;
        ctx->has_error = true;
        ctx->finish_time = Clock::now();
    }
    return 0;
}

cv::Mat expand2square(const cv::Mat &img, const cv::Scalar &background_color)
{
    int width = img.cols;
    int height = img.rows;
    if (width == height) {
        return img.clone();
    }

    int size = std::max(width, height);
    cv::Mat result(size, size, img.type(), background_color);
    int x_offset = (size - width) / 2;
    int y_offset = (size - height) / 2;
    cv::Rect roi(x_offset, y_offset, width, height);
    img.copyTo(result(roi));
    return result;
}

void print_usage(const char *prog)
{
    fprintf(stderr,
            "Usage: %s image_path encoder_model_path llm_model_path prompt "
            "max_new_tokens max_context_len rknn_core_num "
            "[img_start] [img_end] [img_content]\n",
            prog);
}

void print_metric(const char *name, double value_ms)
{
    printf("%-24s %10.2f ms\n", name, value_ms);
}

}  // namespace

int main(int argc, char **argv)
{
    if (argc < 8) {
        print_usage(argv[0]);
        return -1;
    }

    signal(SIGINT, exit_handler);
    signal(SIGTERM, exit_handler);

    const char *image_path = argv[1];
    const char *encoder_model_path = argv[2];
    const char *llm_model_path = argv[3];
    const char *prompt = argv[4];
    const int max_new_tokens = std::atoi(argv[5]);
    const int max_context_len = std::atoi(argv[6]);
    const int core_num = std::atoi(argv[7]);

    RKLLMParam param = rkllm_createDefaultParam();
    param.model_path = llm_model_path;
    param.top_k = 1;
    param.max_new_tokens = max_new_tokens;
    param.max_context_len = max_context_len;
    param.skip_special_token = true;
    param.extend_param.base_domain_id = 0;
    param.extend_param.embed_flash = 1;
    param.img_start = "<|vision_start|>";
    param.img_end = "<|vision_end|>";
    param.img_content = "<|image_pad|>";

    if (argc > 8) param.img_start = argv[8];
    if (argc > 9) param.img_end = argv[9];
    if (argc > 10) param.img_content = argv[10];

    memset(&g_imgenc_ctx, 0, sizeof(g_imgenc_ctx));

    const TimePoint benchmark_start = Clock::now();

    TimePoint stage_start = Clock::now();
    int ret = init_imgenc(encoder_model_path, &g_imgenc_ctx, core_num);
    TimePoint stage_end = Clock::now();
    if (ret != 0) {
        fprintf(stderr, "init_imgenc failed: %d\n", ret);
        return -1;
    }
    g_imgenc_initialized = true;
    const double encoder_load_ms = elapsed_ms(stage_start, stage_end);

    stage_start = Clock::now();
    cv::Mat img = cv::imread(image_path);
    stage_end = Clock::now();
    if (img.empty()) {
        fprintf(stderr, "Failed to load image: %s\n", image_path);
        release_imgenc(&g_imgenc_ctx);
        memset(&g_imgenc_ctx, 0, sizeof(g_imgenc_ctx));
        g_imgenc_initialized = false;
        return -1;
    }
    const double image_load_ms = elapsed_ms(stage_start, stage_end);

    stage_start = Clock::now();
    cv::cvtColor(img, img, cv::COLOR_BGR2RGB);
    stage_end = Clock::now();
    const double color_convert_ms = elapsed_ms(stage_start, stage_end);

    stage_start = Clock::now();
    cv::Scalar background_color(127.5, 127.5, 127.5);
    cv::Mat square_img = expand2square(img, background_color);
    stage_end = Clock::now();
    const double expand_ms = elapsed_ms(stage_start, stage_end);

    stage_start = Clock::now();
    const size_t image_width = g_imgenc_ctx.model_width;
    const size_t image_height = g_imgenc_ctx.model_height;
    cv::Mat resized_img;
    cv::resize(square_img, resized_img, cv::Size(image_width, image_height), 0, 0, cv::INTER_LINEAR);
    stage_end = Clock::now();
    const double resize_ms = elapsed_ms(stage_start, stage_end);

    const size_t n_image_tokens = g_imgenc_ctx.model_image_token;
    const size_t image_embed_len = g_imgenc_ctx.model_embed_size;
    const size_t n_embed_output = g_imgenc_ctx.io_num.n_output;
    const size_t rkllm_image_embed_len = n_image_tokens * image_embed_len * n_embed_output;
    std::vector<float> img_vec(rkllm_image_embed_len, 0.0f);

    stage_start = Clock::now();
    ret = run_imgenc(&g_imgenc_ctx, resized_img.data, img_vec.data());
    stage_end = Clock::now();
    if (ret != 0) {
        fprintf(stderr, "run_imgenc failed: %d\n", ret);
        release_imgenc(&g_imgenc_ctx);
        memset(&g_imgenc_ctx, 0, sizeof(g_imgenc_ctx));
        g_imgenc_initialized = false;
        return -1;
    }
    const double vision_encode_ms = elapsed_ms(stage_start, stage_end);

    // Free encoder resources before loading the LLM. On low-memory targets
    // the encoder and LLM cannot always coexist in memory.
    ret = release_imgenc(&g_imgenc_ctx);
    if (ret != 0) {
        fprintf(stderr, "release_imgenc failed: %d\n", ret);
        return -1;
    }
    memset(&g_imgenc_ctx, 0, sizeof(g_imgenc_ctx));
    g_imgenc_initialized = false;

    stage_start = Clock::now();
    ret = rkllm_init(&g_llm_handle, &param, benchmark_callback);
    stage_end = Clock::now();
    if (ret != 0) {
        fprintf(stderr, "rkllm_init failed: %d\n", ret);
        exit_handler(-1);
    }
    const double llm_load_ms = elapsed_ms(stage_start, stage_end);

    RKLLMInput rkllm_input;
    memset(&rkllm_input, 0, sizeof(rkllm_input));
    rkllm_input.input_type = RKLLM_INPUT_MULTIMODAL;
    rkllm_input.role = "user";
    rkllm_input.multimodal_input.prompt = (char *)prompt;
    rkllm_input.multimodal_input.image_embed = img_vec.data();
    rkllm_input.multimodal_input.n_image_tokens = n_image_tokens;
    rkllm_input.multimodal_input.n_image = 1;
    rkllm_input.multimodal_input.image_height = image_height;
    rkllm_input.multimodal_input.image_width = image_width;

    RKLLMInferParam infer_param;
    memset(&infer_param, 0, sizeof(infer_param));
    infer_param.mode = RKLLM_INFER_GENERATE;
    infer_param.keep_history = 0;

    BenchmarkContext ctx;
    ctx.run_start = Clock::now();
    ret = rkllm_run(g_llm_handle, &rkllm_input, &infer_param, &ctx);
    if (ret != 0) {
        fprintf(stderr, "rkllm_run failed: %d\n", ret);
        exit_handler(-1);
    }

    if (!ctx.finished) {
        ctx.finish_time = Clock::now();
    }

    const double ttft_wall_ms = ctx.first_token_seen ? elapsed_ms(ctx.run_start, ctx.first_token_time) : -1.0;
    const double llm_run_wall_ms = elapsed_ms(ctx.run_start, ctx.finish_time);
    const double preprocess_total_ms = image_load_ms + color_convert_ms + expand_ms + resize_ms;
    const double end_to_end_ms = elapsed_ms(benchmark_start, ctx.finish_time);
    const double total_load_ms = encoder_load_ms + llm_load_ms;
    const double decode_throughput =
        (ctx.perf.generate_time_ms > 0.0f && ctx.perf.generate_tokens > 0)
            ? (1000.0 * ctx.perf.generate_tokens / ctx.perf.generate_time_ms)
            : 0.0;
    const double end_to_end_throughput =
        (llm_run_wall_ms > 0.0 && ctx.perf.generate_tokens > 0)
            ? (1000.0 * ctx.perf.generate_tokens / llm_run_wall_ms)
            : 0.0;
    const double non_decode_overhead_ms =
        llm_run_wall_ms - static_cast<double>(ctx.perf.prefill_time_ms) - static_cast<double>(ctx.perf.generate_time_ms);
    const double llm_accounted_ms =
        static_cast<double>(ctx.perf.prefill_time_ms) + static_cast<double>(ctx.perf.generate_time_ms);

    printf("\n========== Multimodal Benchmark ==========\n");
    printf("image_path                %s\n", image_path);
    printf("encoder_model             %s\n", encoder_model_path);
    printf("llm_model                 %s\n", llm_model_path);
    printf("prompt                    %s\n", prompt);
    printf("image_size                %dx%d -> %zux%zu\n", img.cols, img.rows, image_width, image_height);
    printf("image_tokens              %zu\n", n_image_tokens);
    printf("embed_size                %zu x %zu\n", image_embed_len, n_embed_output);

    printf("\n[Load]\n");
    print_metric("encoder_model_load", encoder_load_ms);
    print_metric("llm_model_load", llm_load_ms);
    print_metric("total_model_load", total_load_ms);

    printf("\n[Vision Preprocess]\n");
    print_metric("image_load", image_load_ms);
    print_metric("color_convert", color_convert_ms);
    print_metric("expand_to_square", expand_ms);
    print_metric("resize", resize_ms);
    print_metric("vision_preprocess_total", preprocess_total_ms);

    printf("\n[Inference]\n");
    print_metric("vision_encode", vision_encode_ms);
    if (ttft_wall_ms >= 0.0) {
        print_metric("ttft_wall", ttft_wall_ms);
    } else {
        printf("%-24s %10s\n", "ttft_wall", "N/A");
    }
    print_metric("prefill_time", ctx.perf.prefill_time_ms);
    print_metric("decode_time", ctx.perf.generate_time_ms);
    print_metric("llm_accounted", llm_accounted_ms);
    print_metric("non_decode_overhead", non_decode_overhead_ms);
    print_metric("llm_run_wall", llm_run_wall_ms);
    print_metric("end_to_end", end_to_end_ms);

    printf("\n[Tokens]\n");
    printf("%-24s %10d\n", "prefill_tokens", ctx.perf.prefill_tokens);
    printf("%-24s %10d\n", "decode_tokens", ctx.perf.generate_tokens);
    printf("%-24s %10d\n", "callback_chunks", ctx.callback_chunks);
    printf("%-24s %10.2f tok/s\n", "decode_throughput", decode_throughput);
    printf("%-24s %10.2f tok/s\n", "e2e_throughput", end_to_end_throughput);
    printf("%-24s %10.2f MB\n", "memory_usage", ctx.perf.memory_usage_mb);

    printf("\n[Notes]\n");
    printf("  - ttft_wall is measured externally from rkllm_run() to the first callback chunk.\n");
    printf("  - prefill_time/decode_time come from RKLLMPerfStat reported by the SDK.\n");
    printf("  - callback_chunks counts callback invocations, not decoded token count.\n");
    if (!ctx.first_token_seen && ctx.perf.generate_tokens > 0) {
        printf("  - warning: generate_tokens > 0 but no first callback chunk was observed.\n");
    }
    if (ctx.callback_chunks > 0 && ctx.perf.generate_tokens > 0 && ctx.callback_chunks != ctx.perf.generate_tokens) {
        printf("  - note: callback chunk count differs from decode token count, so callbacks are not token-granular.\n");
    }

    if (!ctx.response.empty()) {
        printf("\n[Response]\n%s\n", ctx.response.c_str());
    }

    if (ctx.has_error) {
        fprintf(stderr, "\nBenchmark finished with inference callback error.\n");
    }

    rkllm_destroy(g_llm_handle);
    g_llm_handle = nullptr;
    return ctx.has_error ? -1 : 0;
}
