// sherpa-onnx/qwen3-summary/qwen3-summary.h
//
// Swift-friendly C API for the independent Qwen3 summary module derived from
// qwen3.c/runq.c. Model assets are expected to be provided by the app bundle.

#ifndef SHERPA_ONNX_QWEN3_SUMMARY_QWEN3_SUMMARY_H_
#define SHERPA_ONNX_QWEN3_SUMMARY_QWEN3_SUMMARY_H_

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define SHERPA_ONNX_QWEN3_SUMMARY_OK 0
#define SHERPA_ONNX_QWEN3_SUMMARY_ERROR_INVALID_ARGUMENT 1
#define SHERPA_ONNX_QWEN3_SUMMARY_ERROR_CONTEXT_OVERFLOW 2
#define SHERPA_ONNX_QWEN3_SUMMARY_ERROR_OUT_OF_MEMORY 3
#define SHERPA_ONNX_QWEN3_SUMMARY_ERROR_PROMPT_RENDER_FAILED 4
#define SHERPA_ONNX_QWEN3_SUMMARY_ERROR_INTERNAL 99

#define SHERPA_ONNX_QWEN3_SUMMARY_FINISH_EOS 0
#define SHERPA_ONNX_QWEN3_SUMMARY_FINISH_MAX_TOKENS 1
#define SHERPA_ONNX_QWEN3_SUMMARY_FINISH_CANCELLED 2
#define SHERPA_ONNX_QWEN3_SUMMARY_FINISH_ERROR 3

#define SHERPA_ONNX_QWEN3_SUMMARY_PHASE_RENDER_PROMPT 0
#define SHERPA_ONNX_QWEN3_SUMMARY_PHASE_TOKENIZE 1
#define SHERPA_ONNX_QWEN3_SUMMARY_PHASE_PREFILL 2
#define SHERPA_ONNX_QWEN3_SUMMARY_PHASE_GENERATE 3
#define SHERPA_ONNX_QWEN3_SUMMARY_PHASE_FINISH 4

typedef struct SherpaOnnxQwen3Summary SherpaOnnxQwen3Summary;

typedef struct SherpaOnnxQwen3SummaryConfig {
  const char *model_path;
  const char *tokenizer_path;
  const char *template_base_path;
  int32_t context_length;
  int32_t max_new_tokens;
  int32_t num_threads;
  float temperature;
  float top_p;
  uint64_t seed;
  int32_t enable_thinking;
  int32_t debug;
} SherpaOnnxQwen3SummaryConfig;

typedef struct SherpaOnnxQwen3SummaryRequest {
  const char *text;
  const char *system_prompt;
  const char *instruction;
  int32_t max_new_tokens;
  float temperature;
  float top_p;
  uint64_t seed;
  int32_t enable_streaming;
} SherpaOnnxQwen3SummaryRequest;

typedef struct SherpaOnnxQwen3SummaryResult {
  const char *text;
  int32_t finish_reason;
  int32_t prompt_tokens;
  int32_t generated_tokens;
  int32_t error_code;
  const char *error_message;
  double elapsed_ms;
} SherpaOnnxQwen3SummaryResult;

typedef int32_t (*SherpaOnnxQwen3SummaryCallback)(const char *piece,
                                                  void *user_data);

// Progress callback used by SherpaOnnxQwen3SummaryGenerateWithProgressCallback.
// phase is one of SHERPA_ONNX_QWEN3_SUMMARY_PHASE_*.
// current/total represent phase-local progress when known.
// piece is non-null only for generated text pieces during PHASE_GENERATE.
// Return 0 to continue, non-zero to cancel generation.
typedef int32_t (*SherpaOnnxQwen3SummaryProgressCallback)(
    int32_t phase, int32_t current, int32_t total, const char *piece,
    void *user_data);

const SherpaOnnxQwen3Summary *SherpaOnnxCreateQwen3Summary(
    const SherpaOnnxQwen3SummaryConfig *config);

void SherpaOnnxDestroyQwen3Summary(const SherpaOnnxQwen3Summary *summary);

void SherpaOnnxQwen3SummaryReset(const SherpaOnnxQwen3Summary *summary);

void SherpaOnnxQwen3SummaryCancel(const SherpaOnnxQwen3Summary *summary);

const char *SherpaOnnxQwen3SummaryGetLastError(
    const SherpaOnnxQwen3Summary *summary);

const SherpaOnnxQwen3SummaryResult *SherpaOnnxQwen3SummaryGenerate(
    const SherpaOnnxQwen3Summary *summary,
    const SherpaOnnxQwen3SummaryRequest *request);

const SherpaOnnxQwen3SummaryResult *SherpaOnnxQwen3SummaryGenerateWithCallback(
    const SherpaOnnxQwen3Summary *summary,
    const SherpaOnnxQwen3SummaryRequest *request,
    SherpaOnnxQwen3SummaryCallback callback, void *user_data);

const SherpaOnnxQwen3SummaryResult *
SherpaOnnxQwen3SummaryGenerateWithProgressCallback(
    const SherpaOnnxQwen3Summary *summary,
    const SherpaOnnxQwen3SummaryRequest *request,
    SherpaOnnxQwen3SummaryProgressCallback callback, void *user_data);

void SherpaOnnxDestroyQwen3SummaryResult(
    const SherpaOnnxQwen3SummaryResult *result);

#ifdef __cplusplus
}
#endif

#endif  // SHERPA_ONNX_QWEN3_SUMMARY_QWEN3_SUMMARY_H_
