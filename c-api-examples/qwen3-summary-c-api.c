// c-api-examples/qwen3-summary-c-api.c
//
// Minimal runner for the independent Qwen3 summary C API.

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "sherpa-onnx/c-api/c-api.h"

static void PrintUsage(const char *prog) {
  fprintf(stderr,
          "Usage:\n"
          "  %s <small.bin> <text> [max_new_tokens] [num_threads]\n\n"
          "Example:\n"
          "  %s ./small.bin \"今天會議討論第三季產品規劃，工程本週完成重構。\" 64 4\n\n"
          "The tokenizer and templates are expected next to the model path:\n"
          "  small.bin.tokenizer\n"
          "  small.bin.template*\n",
          prog, prog);
}

static int32_t OnProgress(int32_t phase, int32_t current, int32_t total,
                          const char *piece, void *user_data) {
  (void)user_data;
  if (phase == SHERPA_ONNX_QWEN3_SUMMARY_PHASE_RENDER_PROMPT) {
    fprintf(stderr, "[summary] rendering prompt\n");
  } else if (phase == SHERPA_ONNX_QWEN3_SUMMARY_PHASE_TOKENIZE) {
    if (current == 0) {
      fprintf(stderr, "[summary] tokenizing prompt; token_capacity=%d\n", total);
    } else {
      fprintf(stderr, "[summary] tokenized prompt; prompt_tokens=%d context=%d\n",
              current, total);
    }
  } else if (phase == SHERPA_ONNX_QWEN3_SUMMARY_PHASE_PREFILL) {
    fprintf(stderr, "\r[summary] prefill %d/%d", current, total);
    fflush(stderr);
    if (current + 1 >= total) fprintf(stderr, "\n");
  } else if (phase == SHERPA_ONNX_QWEN3_SUMMARY_PHASE_GENERATE && piece) {
    fputs(piece, stdout);
    fflush(stdout);
  } else if (phase == SHERPA_ONNX_QWEN3_SUMMARY_PHASE_FINISH) {
    fprintf(stderr, "\n[summary] finished generation progress; generated=%d/%d\n",
            current, total);
  }
  return 0;
}

int main(int argc, char *argv[]) {
  if (argc == 2 &&
      (strcmp(argv[1], "--help") == 0 || strcmp(argv[1], "-h") == 0)) {
    PrintUsage(argv[0]);
    return 0;
  }

  if (argc < 3) {
    PrintUsage(argv[0]);
    return 1;
  }

  const char *model_path = argv[1];
  const char *text = argv[2];
  int32_t max_new_tokens = argc >= 4 ? atoi(argv[3]) : 512;
  if (max_new_tokens <= 0) max_new_tokens = 512;
  int32_t num_threads = argc >= 5 ? atoi(argv[4]) : 4;
  if (num_threads <= 0) num_threads = 1;

  SherpaOnnxQwen3SummaryConfig config;
  memset(&config, 0, sizeof(config));
  config.model_path = model_path;
  config.context_length = 4096;
  config.max_new_tokens = max_new_tokens;
  config.num_threads = num_threads;
  config.temperature = 0.0f;
  config.top_p = 1.0f;
  config.seed = 42;
  config.enable_thinking = 0;

  const SherpaOnnxQwen3Summary *summary =
      SherpaOnnxCreateQwen3Summary(&config);
  if (!summary) {
    fprintf(stderr, "Failed to create Qwen3 summary handle. Check model, tokenizer, and template files.\n");
    return 1;
  }

  const char *instruction =
      "你是一個中文語音紀錄總結專家，用繁體中文生成總結以及摘要，內容意義必須通順能了解，不需結尾提示進一步動作。以下是語音記錄的逐字稿:";

  SherpaOnnxQwen3SummaryRequest request;
  memset(&request, 0, sizeof(request));
  request.text = text;
  request.system_prompt = "";
  request.instruction = instruction;
  request.max_new_tokens = max_new_tokens;
  request.temperature = 0.0f;
  request.top_p = 1.0f;
  request.seed = 42;
  request.enable_streaming = 1;

  const SherpaOnnxQwen3SummaryResult *result =
      SherpaOnnxQwen3SummaryGenerateWithProgressCallback(summary, &request,
                                                         OnProgress, NULL);
  fputc('\n', stdout);

  if (!result) {
    fprintf(stderr, "Generation failed: %s\n",
            SherpaOnnxQwen3SummaryGetLastError(summary));
    SherpaOnnxDestroyQwen3Summary(summary);
    return 1;
  }

  if (result->error_code != SHERPA_ONNX_QWEN3_SUMMARY_OK) {
    fprintf(stderr, "Generation error (%d): %s\n", result->error_code,
            result->error_message ? result->error_message : "");
    SherpaOnnxDestroyQwen3SummaryResult(result);
    SherpaOnnxDestroyQwen3Summary(summary);
    return 1;
  }

  fprintf(stderr,
          "\n[prompt_tokens=%d generated_tokens=%d finish_reason=%d elapsed=%.2fms]\n",
          result->prompt_tokens, result->generated_tokens,
          result->finish_reason, result->elapsed_ms);

  SherpaOnnxDestroyQwen3SummaryResult(result);
  SherpaOnnxDestroyQwen3Summary(summary);
  return 0;
}
