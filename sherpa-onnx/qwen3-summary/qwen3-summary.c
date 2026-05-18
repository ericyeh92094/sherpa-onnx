/* Reusable Qwen3 summary inference module derived from qwen3.c/runq.c.
 *
 * This file intentionally has no CLI main(). It exposes a Swift-friendly C ABI
 * through qwen3-summary.h.
 */

#include "sherpa-onnx/qwen3-summary/qwen3-summary.h"

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <time.h>
#include <math.h>
#include <string.h>
#include <fcntl.h>
#if defined _WIN32
    #include "win.h"
#else
    #include <unistd.h>
    #include <sys/mman.h>
    #include <pthread.h>
#endif

#if defined(_OPENMP)
    #include <omp.h>
#endif

// Apple Silicon optimizations
#if defined(__APPLE__) && defined(__aarch64__)
    #define USE_ACCELERATE 1
    #define USE_NEON 1
    #include <Accelerate/Accelerate.h>
    #include <arm_neon.h>
#endif

// ----------------------------------------------------------------------------
// Globals
static int GS = 0; // group size global for quantization of the weights

// Maximum input prompt buffer size
#define PROMPT_BUFFER_SIZE 32768

#if defined(USE_NEON)
static inline float qwen3_neon_sum_f32(float32x4_t v) {
    return vaddvq_f32(v);
}

static float qwen3_dot_f32(const float *a, const float *b, int n) {
    float32x4_t sum0 = vdupq_n_f32(0.0f);
    float32x4_t sum1 = vdupq_n_f32(0.0f);
    float32x4_t sum2 = vdupq_n_f32(0.0f);
    float32x4_t sum3 = vdupq_n_f32(0.0f);
    int i = 0;
    for (; i <= n - 16; i += 16) {
        sum0 = vfmaq_f32(sum0, vld1q_f32(a + i), vld1q_f32(b + i));
        sum1 = vfmaq_f32(sum1, vld1q_f32(a + i + 4), vld1q_f32(b + i + 4));
        sum2 = vfmaq_f32(sum2, vld1q_f32(a + i + 8), vld1q_f32(b + i + 8));
        sum3 = vfmaq_f32(sum3, vld1q_f32(a + i + 12), vld1q_f32(b + i + 12));
    }
    float32x4_t sum = vaddq_f32(vaddq_f32(sum0, sum1), vaddq_f32(sum2, sum3));
    for (; i <= n - 4; i += 4) {
        sum = vfmaq_f32(sum, vld1q_f32(a + i), vld1q_f32(b + i));
    }
    float out = qwen3_neon_sum_f32(sum);
    for (; i < n; ++i) out += a[i] * b[i];
    return out;
}

static float qwen3_sumsq_f32(const float *x, int n) {
    float32x4_t sum0 = vdupq_n_f32(0.0f);
    float32x4_t sum1 = vdupq_n_f32(0.0f);
    int i = 0;
    for (; i <= n - 8; i += 8) {
        float32x4_t x0 = vld1q_f32(x + i);
        float32x4_t x1 = vld1q_f32(x + i + 4);
        sum0 = vfmaq_f32(sum0, x0, x0);
        sum1 = vfmaq_f32(sum1, x1, x1);
    }
    float32x4_t sum = vaddq_f32(sum0, sum1);
    for (; i <= n - 4; i += 4) {
        float32x4_t x0 = vld1q_f32(x + i);
        sum = vfmaq_f32(sum, x0, x0);
    }
    float out = qwen3_neon_sum_f32(sum);
    for (; i < n; ++i) out += x[i] * x[i];
    return out;
}

static void qwen3_scale_mul_f32(float *o, const float *x, const float *w,
                                float scale, int n) {
    float32x4_t scale_vec = vdupq_n_f32(scale);
    int i = 0;
    for (; i <= n - 8; i += 8) {
        float32x4_t x0 = vld1q_f32(x + i);
        float32x4_t w0 = vld1q_f32(w + i);
        float32x4_t x1 = vld1q_f32(x + i + 4);
        float32x4_t w1 = vld1q_f32(w + i + 4);
        vst1q_f32(o + i, vmulq_f32(vmulq_f32(x0, scale_vec), w0));
        vst1q_f32(o + i + 4, vmulq_f32(vmulq_f32(x1, scale_vec), w1));
    }
    for (; i <= n - 4; i += 4) {
        float32x4_t x0 = vld1q_f32(x + i);
        float32x4_t w0 = vld1q_f32(w + i);
        vst1q_f32(o + i, vmulq_f32(vmulq_f32(x0, scale_vec), w0));
    }
    for (; i < n; ++i) o[i] = w[i] * (scale * x[i]);
}

static void qwen3_add_inplace_f32(float *x, const float *y, int n) {
    int i = 0;
    for (; i <= n - 8; i += 8) {
        vst1q_f32(x + i, vaddq_f32(vld1q_f32(x + i), vld1q_f32(y + i)));
        vst1q_f32(x + i + 4,
                  vaddq_f32(vld1q_f32(x + i + 4), vld1q_f32(y + i + 4)));
    }
    for (; i <= n - 4; i += 4) {
        vst1q_f32(x + i, vaddq_f32(vld1q_f32(x + i), vld1q_f32(y + i)));
    }
    for (; i < n; ++i) x[i] += y[i];
}

static void qwen3_scaled_add_inplace_f32(float *x, const float *y, float scale,
                                         int n) {
    float32x4_t scale_vec = vdupq_n_f32(scale);
    int i = 0;
    for (; i <= n - 8; i += 8) {
        float32x4_t x0 = vld1q_f32(x + i);
        float32x4_t y0 = vld1q_f32(y + i);
        float32x4_t x1 = vld1q_f32(x + i + 4);
        float32x4_t y1 = vld1q_f32(y + i + 4);
        vst1q_f32(x + i, vfmaq_f32(x0, y0, scale_vec));
        vst1q_f32(x + i + 4, vfmaq_f32(x1, y1, scale_vec));
    }
    for (; i <= n - 4; i += 4) {
        float32x4_t x0 = vld1q_f32(x + i);
        float32x4_t y0 = vld1q_f32(y + i);
        vst1q_f32(x + i, vfmaq_f32(x0, y0, scale_vec));
    }
    for (; i < n; ++i) x[i] += scale * y[i];
}

static void qwen3_apply_rope_f32(float *x, const float *cos_cache,
                                 const float *sin_cache, int half) {
    int j = 0;
    for (; j <= half - 4; j += 4) {
        float32x4_t xr = vld1q_f32(x + j);
        float32x4_t xi = vld1q_f32(x + half + j);
        float32x4_t c = vld1q_f32(cos_cache + j);
        float32x4_t s = vld1q_f32(sin_cache + j);
        float32x4_t real = vmlsq_f32(vmulq_f32(xr, c), xi, s);
        float32x4_t imag = vmlaq_f32(vmulq_f32(xr, s), xi, c);
        vst1q_f32(x + j, real);
        vst1q_f32(x + half + j, imag);
    }
    for (; j < half; ++j) {
        float c = cos_cache[j], s = sin_cache[j];
        float xr = x[j], xi = x[j + half];
        x[j] = xr * c - xi * s;
        x[j + half] = xr * s + xi * c;
    }
}
#endif

// ----------------------------------------------------------------------------
// Transformer model

typedef struct {
    int magic_number; // checkpoint magic number
    int version; // file format version
    int dim; // transformer dimension
    int hidden_dim; // for ffn layers
    int n_layers; // number of layers
    int n_heads; // number of query heads
    int n_kv_heads; // number of key/value heads (can be < query heads because of multiquery)
    int vocab_size; // vocabulary size, usually 256 (byte-level)
    int seq_len; // max sequence length
    int head_dim; // head dimension
    int shared_classifier; // 1 if wcls == p_tokens
    int group_size; // quantization group size (export.py uses 64)
} Config;

typedef struct {
    int8_t *q;    // quantized values
    float *s; // scaling factors
} QuantizedTensor;

typedef struct Qwen3ThreadPool Qwen3ThreadPool;

typedef struct {
    // token embedding table
    QuantizedTensor *q_tokens; // (vocab_size, dim)
    float *token_embedding_table; // same, but dequantized
    // weights for rmsnorms
    float *rms_att_weight; // (layer, dim) rmsnorm weights
    float *rms_ffn_weight; // (layer, dim)
    // weights for matmuls. note dim == n_heads * head_size
    QuantizedTensor *wq; // (layer, dim, n_heads * head_size)
    QuantizedTensor *wk; // (layer, dim, n_kv_heads * head_size)
    QuantizedTensor *wv; // (layer, dim, n_kv_heads * head_size)
    QuantizedTensor *wo; // (layer, n_heads * head_size, dim)
    // QK-RMSNorm for Qwen3
    float *q_norm_weights;
    float *k_norm_weights;
    // weights for ffn
    QuantizedTensor *w1; // (layer, hidden_dim, dim)
    QuantizedTensor *w2; // (layer, dim, hidden_dim)
    QuantizedTensor *w3; // (layer, hidden_dim, dim)
    // final rmsnorm
    float *rms_final_weight; // (dim,)
    // (optional) classifier weights for the logits, on the last layer
    QuantizedTensor *wcls;
} TransformerWeights;

typedef struct {
    // current wave of activations
    float *x; // activation at current time stamp (dim,)
    float *xb; // same, but inside a residual branch (dim,)
    float *hb; // buffer for hidden dimension in the ffn (hidden_dim,)
    float *hb2; // buffer for hidden dimension in the ffn (hidden_dim,)
    QuantizedTensor xq; // quantized x (dim,)
    QuantizedTensor hq; // quantized hb (hidden_dim,)
    float *q; // query (dim,)
    float *k; // key (dim,)
    float *v; // value (dim,)
    float *att; // buffer for scores/attention values (n_heads, seq_len)
    float *logits; // output logits
    // kv cache
    float *key_cache;   // (layer, seq_len, dim)
    float *value_cache; // (layer, seq_len, dim)
} RunState;

typedef struct {
    Config config; // the hyperparameters of the architecture (the blueprint)
    TransformerWeights weights; // the weights of the model
    RunState state; // buffers for the "wave" of activations in the forward pass
    Qwen3ThreadPool *thread_pool; // persistent worker pool for CPU inference
    float *data; // memory mapped data pointer
    ssize_t file_size; // size of the checkpoint file in bytes
} Transformer;

static Qwen3ThreadPool *qwen3_thread_pool_create(int num_threads);
static void qwen3_thread_pool_destroy(Qwen3ThreadPool *pool);
static int qwen3_thread_pool_run_matmul(Qwen3ThreadPool *pool, float *xout,
                                        QuantizedTensor *x, QuantizedTensor *w,
                                        int n, int d);
static int qwen3_thread_pool_run_attention(Qwen3ThreadPool *pool,
                                           Transformer *transformer,
                                           int layer, int pos, int n_heads);

// ----------------------------------------------------------------------------
// Initialization and cleanup

static void malloc_run_state(RunState* s, Config *p) {
    // we calloc instead of malloc to keep valgrind happy
    int all_heads_dim = p->n_heads * p->head_dim;
    int kv_dim = p->n_kv_heads * p->head_dim;

    s->x = calloc(p->dim, sizeof(float));
    s->xb = calloc(all_heads_dim, sizeof(float));
    s->hb = calloc(p->hidden_dim, sizeof(float));
    s->hb2 = calloc(p->hidden_dim, sizeof(float));
    s->xq = (QuantizedTensor) { .q = calloc(all_heads_dim, sizeof(int8_t)), .s = calloc(all_heads_dim / GS, sizeof(float)) };
    s->hq = (QuantizedTensor) { .q = calloc(p->hidden_dim, sizeof(int8_t)), .s = calloc(p->hidden_dim / GS, sizeof(float)) };
    s->q = calloc(all_heads_dim, sizeof(float));
    s->att = calloc(p->n_heads * p->seq_len, sizeof(float));
    s->logits = calloc(p->vocab_size, sizeof(float));
    s->key_cache = calloc(p->n_layers * (uint64_t)p->seq_len * kv_dim, sizeof(float));
    s->value_cache = calloc(p->n_layers * (uint64_t)p->seq_len * kv_dim, sizeof(float));

    // ensure all mallocs went fine
    if (!s->x || !s->xb || !s->hb || !s->hb2 || !s->q || !s->att || !s->logits || !s->key_cache || !s->value_cache) {
        fprintf(stderr, "malloc failed!\n");
        exit(EXIT_FAILURE);
    }
}

static void free_run_state(RunState* s) {
    free(s->x);
    free(s->xb);
    free(s->hb);
    free(s->hb2);
    free(s->xq.q);
    free(s->xq.s);
    free(s->hq.q);
    free(s->hq.s);
    free(s->q);
    free(s->att);
    free(s->logits);
    free(s->key_cache);
    free(s->value_cache);
}

// ----------------------------------------------------------------------------
// Quantization functions

static void dequantize(QuantizedTensor *qx, float *x, int n) {
#if defined(USE_NEON)
    // ARM NEON optimized version for Apple Silicon
    int groups = n / GS;
    for (int group = 0; group < groups; group++) {
        float scale = qx->s[group];
        float32x4_t scale_vec = vdupq_n_f32(scale);
        int base = group * GS;
        
        int i = 0;
        for (; i <= GS - 16; i += 16) {
            // Load 16 int8 values
            int8x16_t q_vec = vld1q_s8(&qx->q[base + i]);
            
            // Convert to int16, then int32, then float, and scale
            int16x8_t q_low = vmovl_s8(vget_low_s8(q_vec));
            int16x8_t q_high = vmovl_s8(vget_high_s8(q_vec));
            
            int32x4_t q_i32_0 = vmovl_s16(vget_low_s16(q_low));
            int32x4_t q_i32_1 = vmovl_s16(vget_high_s16(q_low));
            int32x4_t q_i32_2 = vmovl_s16(vget_low_s16(q_high));
            int32x4_t q_i32_3 = vmovl_s16(vget_high_s16(q_high));
            
            float32x4_t f_vec_0 = vmulq_f32(vcvtq_f32_s32(q_i32_0), scale_vec);
            float32x4_t f_vec_1 = vmulq_f32(vcvtq_f32_s32(q_i32_1), scale_vec);
            float32x4_t f_vec_2 = vmulq_f32(vcvtq_f32_s32(q_i32_2), scale_vec);
            float32x4_t f_vec_3 = vmulq_f32(vcvtq_f32_s32(q_i32_3), scale_vec);
            
            vst1q_f32(&x[base + i], f_vec_0);
            vst1q_f32(&x[base + i + 4], f_vec_1);
            vst1q_f32(&x[base + i + 8], f_vec_2);
            vst1q_f32(&x[base + i + 12], f_vec_3);
        }
        
        // Handle remaining elements
        for (; i < GS; i++) {
            x[base + i] = qx->q[base + i] * scale;
        }
    }
#else
    for (int i = 0; i < n; i++)
        x[i] = qx->q[i] * qx->s[i / GS];
#endif
}

static void quantize(QuantizedTensor *qx, float *x, int n) {
#if defined(USE_NEON)
    // ARM NEON optimized version for Apple Silicon
    for (int group = 0; group < n / GS; group++) {
        int base = group * GS;
        
        // Find max absolute value using NEON
        float32x4_t max_vec = vdupq_n_f32(0.0f);
        int i = 0;
        for (; i <= GS - 4; i += 4) {
            float32x4_t val_vec = vld1q_f32(&x[base + i]);
            float32x4_t abs_vec = vabsq_f32(val_vec);
            max_vec = vmaxq_f32(max_vec, abs_vec);
        }
        
        // Horizontal max
        float wmax = vmaxvq_f32(max_vec);
        
        // Handle remaining elements
        for (; i < GS; i++) {
            float val = fabsf(x[base + i]);
            if (val > wmax) wmax = val;
        }
        
        // Calculate and write the scaling factor
        float scale = wmax / 127.0f;
        if (scale == 0.0f) scale = 1.0f; // Avoid division by zero
        qx->s[group] = scale;
        
        float inv_scale = 1.0f / scale;
        float32x4_t inv_scale_vec = vdupq_n_f32(inv_scale);
        
        // Quantize values using NEON
        i = 0;
        for (; i <= GS - 4; i += 4) {
            float32x4_t val_vec = vld1q_f32(&x[base + i]);
            float32x4_t scaled_vec = vmulq_f32(val_vec, inv_scale_vec);
            int32x4_t rounded_vec = vcvtnq_s32_f32(scaled_vec);
            int16x4_t narrow_vec = vqmovn_s32(rounded_vec);
            int8x8_t result = vqmovn_s16(vcombine_s16(narrow_vec, narrow_vec));
            
            qx->q[base + i] = vget_lane_s8(result, 0);
            qx->q[base + i + 1] = vget_lane_s8(result, 1);
            qx->q[base + i + 2] = vget_lane_s8(result, 2);
            qx->q[base + i + 3] = vget_lane_s8(result, 3);
        }
        
        // Handle remaining elements
        for (; i < GS; i++) {
            float quant_value = x[base + i] * inv_scale;
            int8_t quantized = (int8_t) roundf(quant_value);
            qx->q[base + i] = quantized;
        }
    }
#else
    for (int group = 0; group < n / GS; group++) {
        // find the max absolute value in the current group
        float wmax = 0;
        for (int i = 0; i < GS; i++) {
            float val = fabs(x[group * GS + i]);
            if (val > wmax)
                wmax = val;
        }

        // calculate and write the scaling factor
        float scale = wmax / 127.0f;
        qx->s[group] = scale;

        // calculate and write the quantized values
        for (int i = 0; i < GS; i++) {
            float quant_value = x[group * GS + i] / scale; // scale
            int8_t quantized = (int8_t) round(quant_value); // round and clamp
            qx->q[group * GS + i] = quantized;
        }
    }
#endif
}

/* initialize `n` x quantized tensor (with `size_each` elements), starting from memory pointed at *ptr */
static QuantizedTensor *init_quantized_tensors(void **ptr, int n, int size_each) {
    QuantizedTensor *res = malloc(n * sizeof(QuantizedTensor));

    for (int i = 0; i < n; i++) {
        // map quantized int8 values
        res[i].q = (int8_t*)*ptr;
        *ptr = (int8_t*)*ptr + size_each;
        // map scale factors
        res[i].s = (float*)*ptr;
        *ptr = (float*)*ptr + size_each / GS;
    }
    return res;
}

static void memory_map_weights(TransformerWeights *w, Config *p, void *ptr) {
    // first are the parameters that are kept in fp32 (the rmsnorm (1D) weights)
    float *fptr = (float*) ptr; // cast our pointer to float*

    w->rms_att_weight = fptr;
    fptr += p->n_layers * p->dim;
    w->rms_ffn_weight = fptr;
    fptr += p->n_layers * p->dim;
    w->rms_final_weight = fptr;
    fptr += p->dim;
    w->q_norm_weights = fptr;
    fptr += p->n_layers * p->head_dim;
    w->k_norm_weights = fptr;
    fptr += p->n_layers * p->head_dim;

    // now read all the quantized weights
    ptr = (void *)fptr; // now cast the pointer back to void*
    w->q_tokens = init_quantized_tensors(&ptr, 1, p->vocab_size * p->dim);
    // dequantize token embedding table
    w->token_embedding_table = malloc(p->vocab_size * p->dim * sizeof(float));
    dequantize(w->q_tokens, w->token_embedding_table, p->vocab_size * p->dim);

    w->wq = init_quantized_tensors(&ptr, p->n_layers, p->dim * (p->n_heads * p->head_dim));
    w->wk = init_quantized_tensors(&ptr, p->n_layers, p->dim * (p->n_kv_heads * p->head_dim));
    w->wv = init_quantized_tensors(&ptr, p->n_layers, p->dim * (p->n_kv_heads * p->head_dim));
    w->wo = init_quantized_tensors(&ptr, p->n_layers, (p->n_heads * p->head_dim) * p->dim);

    w->w1 = init_quantized_tensors(&ptr, p->n_layers, p->dim * p->hidden_dim);
    w->w2 = init_quantized_tensors(&ptr, p->n_layers, p->hidden_dim * p->dim);
    w->w3 = init_quantized_tensors(&ptr, p->n_layers, p->dim * p->hidden_dim);

    w->wcls = p->shared_classifier ? w->q_tokens : init_quantized_tensors(&ptr, 1, p->dim * p->vocab_size);
}

static void read_checkpoint(char *checkpoint, Config *config, TransformerWeights* weights, float** data, ssize_t* file_size, int ctx_length) {
    FILE *file = fopen(checkpoint, "rb");
    if (!file) { fprintf(stderr, "Couldn't open checkpoint %s\n", checkpoint); exit(EXIT_FAILURE); }

    #if defined _WIN32
        _fseeki64(file, 0, SEEK_END); // move file pointer to end of file
        *file_size = _ftelli64(file); // get the file size, in bytes
    #else
        fseek(file, 0, SEEK_END); // move file pointer to end of file
        *file_size = ftell(file); // get the file size, in bytes
    #endif

    *data = mmap(NULL, *file_size, PROT_READ, MAP_PRIVATE, fileno(file), 0);
    if (*data == MAP_FAILED) { fprintf(stderr, "mmap failed!\n"); exit(EXIT_FAILURE); }
    fclose(file);

    // checkpoint format is 256-byte header, and then the model weights

    memcpy(config, *data, sizeof(Config));
    if (config->magic_number != 0x616a6331) { fprintf(stderr, "File %s is not a qwen3.c checkpoint\n", checkpoint); exit(EXIT_FAILURE); }
    if (config->version != 1) { fprintf(stderr, "Checkpoint %s is version %d, need version 1\n", checkpoint, config->version); exit(EXIT_FAILURE); }

    if (ctx_length != 0 && ctx_length <= config->seq_len)
        config->seq_len = ctx_length;

    GS = config->group_size; // set as global, as it will be used in many places

    void *weights_ptr = ((char *)*data) + 256; // skip the header (256 bytes)
    memory_map_weights(weights, config, weights_ptr);
}

static void build_transformer(Transformer *t, char *checkpoint_path, int ctx_length) {
    // read in the Config and the Weights from the checkpoint
    read_checkpoint(checkpoint_path, &t->config, &t->weights, &t->data, &t->file_size, ctx_length);
    // allocate the RunState buffers
    malloc_run_state(&t->state, &t->config);
}

static void free_transformer(Transformer *t) {
    qwen3_thread_pool_destroy(t->thread_pool);
    t->thread_pool = NULL;

    // free QuantizedTensors
    free(t->weights.q_tokens);
    free(t->weights.token_embedding_table);
    free(t->weights.wq);
    free(t->weights.wk);
    free(t->weights.wv);
    free(t->weights.wo);
    free(t->weights.w1);
    free(t->weights.w2);
    free(t->weights.w3);
    if(t->weights.wcls != t->weights.q_tokens) free(t->weights.wcls);
    // close the memory mapping
    if (t->data != MAP_FAILED) munmap(t->data, t->file_size);
    // free the RunState buffers
    free_run_state(&t->state);
}

// ----------------------------------------------------------------------------
// neural net blocks; the dynamics of the Transformer

static void rmsnorm(float *o, float *x, float *weight, int size) {
#if defined(USE_ACCELERATE)
    // Use vDSP for optimized dot product on Apple Silicon
    float ss;
    vDSP_dotpr(x, 1, x, 1, &ss, size);
    ss = 1.0f / sqrtf((ss / size) + 1e-6f);
    
    // Vectorized multiply: o = weight * (ss * x)
    vDSP_vsmul(x, 1, &ss, o, 1, size);
    vDSP_vmul(o, 1, weight, 1, o, 1, size);
#else
    // calculate sum of squares
    float ss = 0;
    for (int j = 0; j < size; j++)
        ss += x[j] * x[j];

    ss = 1.0f / sqrtf((ss / size) + 1e-6f);

    // normalize and scale
    for (int j = 0; j < size; j++)
        o[j] = weight[j] * (ss * x[j]);
#endif
}

static void softmax(float *x, int size) {
#if defined(USE_ACCELERATE)
    // Find max value (for numerical stability)
    float max_val;
    vDSP_maxv(x, 1, &max_val, size);
    
    // Subtract max and compute exp
    float neg_max = -max_val;
    vDSP_vsadd(x, 1, &neg_max, x, 1, size);
    
    // vForce exp for vectorized exponential
    int n = size;
    vvexpf(x, x, &n);
    
    // Sum all values
    float sum;
    vDSP_sve(x, 1, &sum, size);
    
    // Normalize by dividing by sum
    vDSP_vsdiv(x, 1, &sum, x, 1, size);
#else
    // find max value (for numerical stability)
    float max_val = 0;
    for (int i = 0; i < size; i++)
        if (x[i] > max_val)
            max_val = x[i];

    // exp and sum
    float sum = 0;
    for (int i = 0; i < size; i++) {
        x[i] = expf(x[i] - max_val);
        sum += x[i];
    }

    // normalize
    for (int i = 0; i < size; i++)
        x[i] /= sum;
#endif
}

static void qwen3_matmul_range(float *xout, QuantizedTensor *x,
                               QuantizedTensor *w, int n, int start, int end) {
    // W (d,n) @ x (n,) -> xout (d,)
    // by far the most amount of time is spent inside this little function
    // inputs to this function are both quantized

    for (int i = start; i < end; i++) {
        float val = 0;
        int in = i * n;

#if defined(USE_NEON)
        // ARM NEON optimized inner loop for Apple Silicon
        for (int j = 0; j <= n - GS; j += GS) {
            int32x4_t ival_vec = vdupq_n_s32(0);

            int k = 0;
            for (; k <= GS - 16; k += 16) {
                // Load 16 int8 values from x and w
                int8x16_t x_vec = vld1q_s8(&x->q[j + k]);
                int8x16_t w_vec = vld1q_s8(&w->q[in + j + k]);

                // Multiply and accumulate
                int16x8_t prod_low = vmull_s8(vget_low_s8(x_vec), vget_low_s8(w_vec));
                int16x8_t prod_high = vmull_s8(vget_high_s8(x_vec), vget_high_s8(w_vec));

                // Accumulate into 32-bit
                ival_vec = vpadalq_s16(ival_vec, prod_low);
                ival_vec = vpadalq_s16(ival_vec, prod_high);
            }

            // Horizontal sum of vector
            int32_t ival = vaddvq_s32(ival_vec);

            // Handle remaining elements
            for (; k < GS; k++) {
                ival += x->q[j + k] * w->q[in + j + k];
            }

            val += ((float) ival) * w->s[(in + j) / GS] * x->s[j / GS];
        }
#else
        // do the matmul in groups of GS
        for (int j = 0; j <= n - GS; j += GS) {
            int32_t ival = 0;
            for (int k = 0; k < GS; k++)
                ival += x->q[j + k] * w->q[in + j + k];

            val += ((float) ival) * w->s[(in + j) / GS] * x->s[j / GS];
        }
#endif

        xout[i] = val;
    }
}

static void matmul(Qwen3ThreadPool *pool, float *xout, QuantizedTensor *x,
                   QuantizedTensor *w, int n, int d) {
    if (qwen3_thread_pool_run_matmul(pool, xout, x, w, n, d)) return;
    qwen3_matmul_range(xout, x, w, n, 0, d);
}

static void qwen3_attention_heads_range(Transformer *transformer, int layer,
                                        int pos, int start_head, int end_head) {
    Config *p = &transformer->config;
    RunState *s = &transformer->state;
    int kv_dim = p->n_kv_heads * p->head_dim;
    int kv_mul = p->n_heads / p->n_kv_heads;
    uint64_t loff = layer * (uint64_t)p->seq_len * kv_dim;

    for (int h = start_head; h < end_head; h++) {
        // get the query vector for this head
        float *q = s->q + h * p->head_dim;
        // attention scores for this head
        float *att = s->att + h * p->seq_len;
        // iterate over all timesteps, including the current one
        for (int t = 0; t <= pos; t++) {
            // get the key vector for this head and at this timestep
            float *k = s->key_cache + loff + t * kv_dim + (h / kv_mul) * p->head_dim;
            // calculate the attention score as the dot product of q and k
            float score = 0;
            for (int i = 0; i < p->head_dim; i++)
                score += q[i] * k[i];

            // save the score to the attention buffer
            att[t] = score / sqrtf(p->head_dim);
        }

        // softmax the scores to get attention weights, from 0..pos inclusively
        softmax(att, pos + 1);

        // weighted sum of the values, store back into xb
        float *xb = s->xb + h * p->head_dim;
        memset(xb, 0, p->head_dim * sizeof(float));
        for (int t = 0; t <= pos; t++) {
            // get the value vector for this head and at this timestep
            float *v = s->value_cache + loff + t * kv_dim + (h / kv_mul) * p->head_dim;
            // get the attention weight for this timestep, then accumulate the weighted value into xb
            for (int i = 0; i < p->head_dim; i++)
                xb[i] += att[t] * v[i];
        }
    }
}

static float *forward(Transformer *transformer, int token, int pos) {
    Config *p = &transformer->config;
    TransformerWeights* w = &transformer->weights;
    RunState* s = &transformer->state;
    int kv_dim = p->n_kv_heads * p->head_dim;
    int kv_mul = p->n_heads / p->n_kv_heads; // integer multiplier of the kv sharing in multiquery
    int all_heads_dim = p->n_heads * p->head_dim;

    // copy the token embedding into s->x - optimized with SIMD if available
    float *content_row = w->token_embedding_table + token * p->dim;
#if defined(USE_ACCELERATE)
    // Use cblas for optimized copy on Apple Silicon
    cblas_scopy(p->dim, content_row, 1, s->x, 1);
#elif defined(USE_NEON)
    // ARM NEON optimized copy
    int i = 0;
    for (; i <= p->dim - 16; i += 16) {
        float32x4_t v0 = vld1q_f32(&content_row[i]);
        float32x4_t v1 = vld1q_f32(&content_row[i + 4]);
        float32x4_t v2 = vld1q_f32(&content_row[i + 8]);
        float32x4_t v3 = vld1q_f32(&content_row[i + 12]);
        vst1q_f32(&s->x[i], v0);
        vst1q_f32(&s->x[i + 4], v1);
        vst1q_f32(&s->x[i + 8], v2);
        vst1q_f32(&s->x[i + 12], v3);
    }
    for (; i < p->dim; i++) {
        s->x[i] = content_row[i];
    }
#else
    memcpy(s->x, content_row, p->dim * sizeof(float));
#endif

    // forward all the layers
    for (int l = 0; l < p->n_layers; l++) {
        // save key,value at this time step (pos) to our kv cache
        uint64_t loff = l * (uint64_t)p->seq_len * kv_dim; // kv cache layer offset for convenience

        s->k = s->key_cache + loff + pos * kv_dim;
        s->v = s->value_cache + loff + pos * kv_dim;

        // attention rmsnorm
        rmsnorm(s->xb, s->x, w->rms_att_weight + l * p->dim, p->dim);

        // qkv matmuls for this position
        quantize(&s->xq, s->xb, p->dim);
        matmul(transformer->thread_pool, s->q, &s->xq, w->wq + l, p->dim, all_heads_dim);
        matmul(transformer->thread_pool, s->k, &s->xq, w->wk + l, p->dim, kv_dim);
        matmul(transformer->thread_pool, s->v, &s->xq, w->wv + l, p->dim, kv_dim);

        /* ------------ Q-RMSNorm + rotate each query head ------------- */
        for (int h = 0; h < p->n_heads; h++) {
            float *q = s->q + h * p->head_dim;

            rmsnorm(q, q, w->q_norm_weights + l * p->head_dim, p->head_dim);
            for (int j = 0; j < p->head_dim/2; j++) {
                float freq = powf(1e6, -(float)j / (p->head_dim/2));
                float cos_freq = cosf(pos * freq), sin_freq = sinf(pos * freq);

                float x = q[j]; // real part
                float y = q[j + p->head_dim/2]; // imag part

                q[j] = x * cos_freq - y * sin_freq; // new real
                q[j + p->head_dim/2] = x * sin_freq + y * cos_freq; // new imag
            }
        }

        /* ------------ K-RMSNorm + rotate each key head ------------ */
        for (int h = 0; h < p->n_kv_heads; h++) {
            float *k = s->k + h * p->head_dim;

            rmsnorm(k, k, w->k_norm_weights + l * p->head_dim, p->head_dim);
            for (int j = 0; j < p->head_dim/2; j++) {
                float freq = powf(1e6, -(float)j / (p->head_dim/2));
                float cos_freq = cosf(pos * freq), sin_freq = sinf(pos * freq);

                float x = k[j];
                float y = k[j + p->head_dim/2];

                k[j] = x * cos_freq - y * sin_freq;
                k[j + p->head_dim/2] = x * sin_freq + y * cos_freq;
            }
        }

        // multihead attention. independent heads can run on worker threads
        if (!qwen3_thread_pool_run_attention(transformer->thread_pool,
                                             transformer, l, pos, p->n_heads)) {
            qwen3_attention_heads_range(transformer, l, pos, 0, p->n_heads);
        }

        // final matmul to get the output of the attention
        quantize(&s->xq, s->xb, all_heads_dim);
        matmul(transformer->thread_pool, s->xb, &s->xq, w->wo + l, all_heads_dim, p->dim);

        // residual connection back into s->x
        for (int i = 0; i < p->dim; i++)
            s->x[i] += s->xb[i];

        // ffn rmsnorm
        rmsnorm(s->xb, s->x, w->rms_ffn_weight + l * p->dim, p->dim);

        // Now for FFN in PyTorch we have: self.w2(F.silu(self.w1(x)) * self.w3(x))
        // first calculate self.w1(x) and self.w3(x)
        quantize(&s->xq, s->xb, p->dim);
        matmul(transformer->thread_pool, s->hb, &s->xq, w->w1 + l, p->dim, p->hidden_dim);
        matmul(transformer->thread_pool, s->hb2, &s->xq, w->w3 + l, p->dim, p->hidden_dim);

        // SwiGLU non-linearity
        // silu(x)=x*σ(x), where σ(x) is the logistic sigmoid
        for (int i = 0; i < p->hidden_dim; i++)
            s->hb[i] *= s->hb2[i] * (1.0f / (1.0f + expf(-s->hb[i])));

        // final matmul to get the output of the ffn
        quantize(&s->hq, s->hb, p->hidden_dim);
        matmul(transformer->thread_pool, s->xb, &s->hq, w->w2 + l, p->hidden_dim, p->dim);

        // residual connection
        for (int i = 0; i < p->dim; i++)
            s->x[i] += s->xb[i];
    }

    // final rmsnorm
    rmsnorm(s->x, s->x, w->rms_final_weight, p->dim);

    // classifier into logits
    quantize(&s->xq, s->x, p->dim);
    matmul(transformer->thread_pool, s->logits, &s->xq, w->wcls, p->dim, p->vocab_size);
    return s->logits;
}

#if !defined(_WIN32)
typedef enum {
    QWEN3_PARALLEL_TASK_NONE = 0,
    QWEN3_PARALLEL_TASK_MATMUL = 1,
    QWEN3_PARALLEL_TASK_ATTENTION = 2,
} Qwen3ParallelTask;

struct Qwen3ThreadPool {
    int num_threads;
    int worker_count;
    pthread_t *workers;
    pthread_mutex_t mutex;
    pthread_cond_t start_cond;
    pthread_cond_t done_cond;
    unsigned long generation;
    int stop;
    int active_workers;
    int next_index;
    int end_index;
    int chunk_size;
    Qwen3ParallelTask task;

    float *matmul_xout;
    QuantizedTensor *matmul_x;
    QuantizedTensor *matmul_w;
    int matmul_n;

    Transformer *attention_transformer;
    int attention_layer;
    int attention_pos;
};

static int qwen3_thread_pool_take_range(Qwen3ThreadPool *pool,
                                        int *start, int *end) {
    pthread_mutex_lock(&pool->mutex);
    if (pool->next_index >= pool->end_index) {
        pthread_mutex_unlock(&pool->mutex);
        return 0;
    }

    *start = pool->next_index;
    int next = *start + pool->chunk_size;
    if (next > pool->end_index) next = pool->end_index;
    pool->next_index = next;
    *end = next;
    pthread_mutex_unlock(&pool->mutex);
    return 1;
}

static void qwen3_thread_pool_execute_current(Qwen3ThreadPool *pool) {
    int start = 0;
    int end = 0;
    while (qwen3_thread_pool_take_range(pool, &start, &end)) {
        if (pool->task == QWEN3_PARALLEL_TASK_MATMUL) {
            qwen3_matmul_range(pool->matmul_xout, pool->matmul_x,
                               pool->matmul_w, pool->matmul_n, start, end);
        } else if (pool->task == QWEN3_PARALLEL_TASK_ATTENTION) {
            qwen3_attention_heads_range(pool->attention_transformer,
                                        pool->attention_layer,
                                        pool->attention_pos, start, end);
        }
    }
}

static void *qwen3_thread_pool_worker(void *arg) {
    Qwen3ThreadPool *pool = (Qwen3ThreadPool *)arg;
    unsigned long seen_generation = 0;

    for (;;) {
        pthread_mutex_lock(&pool->mutex);
        while (!pool->stop && seen_generation == pool->generation) {
            pthread_cond_wait(&pool->start_cond, &pool->mutex);
        }
        if (pool->stop) {
            pthread_mutex_unlock(&pool->mutex);
            break;
        }
        seen_generation = pool->generation;
        pthread_mutex_unlock(&pool->mutex);

        qwen3_thread_pool_execute_current(pool);

        pthread_mutex_lock(&pool->mutex);
        pool->active_workers--;
        if (pool->active_workers == 0) {
            pthread_cond_signal(&pool->done_cond);
        }
        pthread_mutex_unlock(&pool->mutex);
    }

    return NULL;
}

static Qwen3ThreadPool *qwen3_thread_pool_create(int num_threads) {
    if (num_threads <= 1) return NULL;
    if (num_threads > 16) num_threads = 16;

    Qwen3ThreadPool *pool = (Qwen3ThreadPool *)calloc(1, sizeof(*pool));
    if (!pool) return NULL;

    pool->num_threads = num_threads;
    pool->worker_count = num_threads - 1;
    pool->workers = (pthread_t *)calloc((size_t)pool->worker_count, sizeof(*pool->workers));
    if (!pool->workers) {
        free(pool);
        return NULL;
    }

    if (pthread_mutex_init(&pool->mutex, NULL) != 0 ||
        pthread_cond_init(&pool->start_cond, NULL) != 0 ||
        pthread_cond_init(&pool->done_cond, NULL) != 0) {
        qwen3_thread_pool_destroy(pool);
        return NULL;
    }

    int created = 0;
    for (; created < pool->worker_count; created++) {
        if (pthread_create(&pool->workers[created], NULL,
                           qwen3_thread_pool_worker, pool) != 0) {
            break;
        }
    }

    if (created != pool->worker_count) {
        pthread_mutex_lock(&pool->mutex);
        pool->stop = 1;
        pthread_cond_broadcast(&pool->start_cond);
        pthread_mutex_unlock(&pool->mutex);
        for (int i = 0; i < created; i++) pthread_join(pool->workers[i], NULL);
        pthread_cond_destroy(&pool->done_cond);
        pthread_cond_destroy(&pool->start_cond);
        pthread_mutex_destroy(&pool->mutex);
        free(pool->workers);
        free(pool);
        return NULL;
    }

    return pool;
}

static void qwen3_thread_pool_destroy(Qwen3ThreadPool *pool) {
    if (!pool) return;

    pthread_mutex_lock(&pool->mutex);
    pool->stop = 1;
    pthread_cond_broadcast(&pool->start_cond);
    pthread_mutex_unlock(&pool->mutex);

    for (int i = 0; i < pool->worker_count; i++) {
        pthread_join(pool->workers[i], NULL);
    }

    pthread_cond_destroy(&pool->done_cond);
    pthread_cond_destroy(&pool->start_cond);
    pthread_mutex_destroy(&pool->mutex);
    free(pool->workers);
    free(pool);
}

static void qwen3_thread_pool_run(Qwen3ThreadPool *pool,
                                  Qwen3ParallelTask task,
                                  int end_index, int chunk_size) {
    pthread_mutex_lock(&pool->mutex);
    pool->task = task;
    pool->next_index = 0;
    pool->end_index = end_index;
    pool->chunk_size = chunk_size > 0 ? chunk_size : 1;
    pool->active_workers = pool->worker_count;
    pool->generation++;
    pthread_cond_broadcast(&pool->start_cond);
    pthread_mutex_unlock(&pool->mutex);

    // The caller participates as one worker, avoiding idle time and reducing
    // the number of background threads needed to use N cores.
    qwen3_thread_pool_execute_current(pool);

    pthread_mutex_lock(&pool->mutex);
    while (pool->active_workers > 0) {
        pthread_cond_wait(&pool->done_cond, &pool->mutex);
    }
    pool->task = QWEN3_PARALLEL_TASK_NONE;
    pthread_mutex_unlock(&pool->mutex);
}

static int qwen3_thread_pool_run_matmul(Qwen3ThreadPool *pool, float *xout,
                                        QuantizedTensor *x, QuantizedTensor *w,
                                        int n, int d) {
    if (!pool || pool->worker_count <= 0 || d < 256) return 0;

    int chunk = d / (pool->num_threads * 8);
    if (chunk < 16) chunk = 16;

    pool->matmul_xout = xout;
    pool->matmul_x = x;
    pool->matmul_w = w;
    pool->matmul_n = n;
    qwen3_thread_pool_run(pool, QWEN3_PARALLEL_TASK_MATMUL, d, chunk);
    return 1;
}

static int qwen3_thread_pool_run_attention(Qwen3ThreadPool *pool,
                                           Transformer *transformer,
                                           int layer, int pos, int n_heads) {
    if (!pool || pool->worker_count <= 0 || n_heads < 2 || pos < 16) return 0;

    pool->attention_transformer = transformer;
    pool->attention_layer = layer;
    pool->attention_pos = pos;
    qwen3_thread_pool_run(pool, QWEN3_PARALLEL_TASK_ATTENTION, n_heads, 1);
    return 1;
}
#else
static Qwen3ThreadPool *qwen3_thread_pool_create(int num_threads) {
    (void)num_threads;
    return NULL;
}

static void qwen3_thread_pool_destroy(Qwen3ThreadPool *pool) {
    (void)pool;
}

static int qwen3_thread_pool_run_matmul(Qwen3ThreadPool *pool, float *xout,
                                        QuantizedTensor *x, QuantizedTensor *w,
                                        int n, int d) {
    (void)pool;
    (void)xout;
    (void)x;
    (void)w;
    (void)n;
    (void)d;
    return 0;
}

static int qwen3_thread_pool_run_attention(Qwen3ThreadPool *pool,
                                           Transformer *transformer,
                                           int layer, int pos, int n_heads) {
    (void)pool;
    (void)transformer;
    (void)layer;
    (void)pos;
    (void)n_heads;
    return 0;
}
#endif

// ----------------------------------------------------------------------------
// Transformer model (continued)

// The Byte Pair Encoding (BPE) Tokenizer that translates strings <-> tokens

// Simple hash table for vocabulary lookup optimization
#define VOCAB_HASH_SIZE 65536
typedef struct {
    char *key;
    int value;
    void *next;
} VocabHashEntry;

// Token cache for repeated prompts
#define TOKEN_CACHE_SIZE 16
typedef struct {
    char *prompt;
    int *tokens;
    int n_tokens;
    unsigned long hash;
} TokenCacheEntry;

// Merge pair cache for BPE optimization
#define MERGE_CACHE_SIZE 8192
typedef struct {
    int token1;
    int token2;
    int merged_id;
    float score;
} MergePairCache;

typedef struct {
    char **vocab;
    float *merge_scores;
    int vocab_size;
    unsigned int max_token_length;
    unsigned int bos_token_id;
    unsigned int eos_token_id;
    char prompt_template[1024];
    char system_prompt_template[1024];
    // Optimizations
    VocabHashEntry **vocab_hash;  // Hash table for fast vocab lookup
    TokenCacheEntry *token_cache;  // Cache for recently encoded prompts
    int cache_size;
    int cache_index;
    MergePairCache *merge_cache;   // Cache for merge pairs
    int merge_cache_size;
} Tokenizer;

static void load_prompt_template(char *checkpoint_path, char *out_template, int with_system_prompt, int enable_thinking) {
    char prompt_path[1024];

    strcpy(prompt_path, checkpoint_path);
    if (with_system_prompt)
        strcat(prompt_path, enable_thinking ? ".template.with-system-and-thinking" : ".template.with-system");
    else
        strcat(prompt_path, enable_thinking ? ".template.with-thinking" : ".template");

    memset(out_template, 0, 1024);
    FILE *file = fopen(prompt_path, "rb");
    if (!file) { fprintf(stderr, "Couldn't load prompt template %s\n", prompt_path); exit(EXIT_FAILURE); }
    fread(out_template, 1024, 1, file);
    fclose(file);
}

// Simple hash function for strings
static unsigned long hash_string(const char *str) {
    unsigned long hash = 5381;
    int c;
    while ((c = *str++))
        hash = ((hash << 5) + hash) + c; // hash * 33 + c
    return hash;
}

// Initialize hash table for vocabulary
static void build_vocab_hash(Tokenizer *t) {
    t->vocab_hash = (VocabHashEntry **)calloc(VOCAB_HASH_SIZE, sizeof(VocabHashEntry *));
    
    for (int i = 0; i < t->vocab_size; i++) {
        if (t->vocab[i] && t->vocab[i][0]) {
            unsigned long hash = hash_string(t->vocab[i]) % VOCAB_HASH_SIZE;
            VocabHashEntry *entry = (VocabHashEntry *)malloc(sizeof(VocabHashEntry));
            entry->key = t->vocab[i];
            entry->value = i;
            entry->next = t->vocab_hash[hash];
            t->vocab_hash[hash] = entry;
        }
    }
}

// Fast vocabulary lookup using hash table
static int str_lookup_fast(const char *str, Tokenizer *t) {
    if (!t->vocab_hash) return -1;
    
    unsigned long hash = hash_string(str) % VOCAB_HASH_SIZE;
    VocabHashEntry *entry = t->vocab_hash[hash];
    
    while (entry) {
        if (strcmp(str, entry->key) == 0)
            return entry->value;
        entry = (VocabHashEntry *)entry->next;
    }
    return -1;
}

static void build_tokenizer(Tokenizer *t, char *checkpoint_path, int vocab_size, int enable_thinking) {
    char tokenizer_path[1024];

    strcpy(tokenizer_path, checkpoint_path);
    strcat(tokenizer_path, ".tokenizer");

    t->vocab_size = vocab_size;
    // malloc space to hold the scores and the strings
    t->vocab = (char **)malloc(vocab_size * sizeof(char *));
    t->merge_scores = (float *)malloc(vocab_size * sizeof(float));

    // read in the file
    FILE *file = fopen(tokenizer_path, "rb");
    if (!file) { fprintf(stderr, "Couldn't load tokenizer model %s\n", tokenizer_path); exit(EXIT_FAILURE); }
    fread(&t->max_token_length, sizeof(int), 1, file);
    fread(&t->bos_token_id, sizeof(int), 1, file);
    fread(&t->eos_token_id, sizeof(int), 1, file);

    int len;

    for (int i = 0; i < vocab_size; i++) {
        if (fread(t->merge_scores + i, sizeof(float), 1, file) != 1) {
            t->vocab[i] = (char *)malloc(1);
            t->vocab[i][0] = 0; // add the string terminating token
        } else {
            fread(&len, sizeof(int), 1, file);
            t->vocab[i] = (char *)malloc(len + 1);
            fread(t->vocab[i], 1, len, file);
            t->vocab[i][len] = 0; // add the string terminating token
        }
    }
    fclose(file);

    load_prompt_template(checkpoint_path, t->prompt_template, 0, enable_thinking);
    load_prompt_template(checkpoint_path, t->system_prompt_template, 1, enable_thinking);
    
    // Build hash table for fast vocabulary lookup
    build_vocab_hash(t);
    
    // Initialize token cache
    t->token_cache = (TokenCacheEntry *)calloc(TOKEN_CACHE_SIZE, sizeof(TokenCacheEntry));
    t->cache_size = TOKEN_CACHE_SIZE;
    t->cache_index = 0;
    
    // Initialize merge pair cache
    t->merge_cache = (MergePairCache *)calloc(MERGE_CACHE_SIZE, sizeof(MergePairCache));
    t->merge_cache_size = 0;
    for (int i = 0; i < MERGE_CACHE_SIZE; i++) {
        t->merge_cache[i].token1 = -1;
        t->merge_cache[i].token2 = -1;
        t->merge_cache[i].merged_id = -1;
        t->merge_cache[i].score = -1e10;
    }
}

static void free_tokenizer(Tokenizer *t) {
    for (int i = 0; i < t->vocab_size; i++) { free(t->vocab[i]); }
    free(t->vocab);
    free(t->merge_scores);
    
    // Free hash table
    if (t->vocab_hash) {
        for (int i = 0; i < VOCAB_HASH_SIZE; i++) {
            VocabHashEntry *entry = t->vocab_hash[i];
            while (entry) {
                VocabHashEntry *next = (VocabHashEntry *)entry->next;
                free(entry);
                entry = next;
            }
        }
        free(t->vocab_hash);
    }
    
    // Free token cache
    if (t->token_cache) {
        for (int i = 0; i < t->cache_size; i++) {
            if (t->token_cache[i].prompt) free(t->token_cache[i].prompt);
            if (t->token_cache[i].tokens) free(t->token_cache[i].tokens);
        }
        free(t->token_cache);
    }
    
    // Free merge cache
    if (t->merge_cache) {
        free(t->merge_cache);
    }
}

static char *decode(Tokenizer *t, int token) {
    return t->vocab[token];
}

static int str_lookup(char *str, char **vocab, int vocab_size) {
    // find a match for str in vocab, return its index or -1 if not found
    for (int i = 0; i < vocab_size; i++)
        if (!strcmp(str, vocab[i]))
            return i;

    return -1;
}

// Check token cache for previously encoded prompts
static int check_token_cache(Tokenizer *t, char *text, int *tokens, int *n_tokens) {
    unsigned long text_hash = hash_string(text);
    
    for (int i = 0; i < t->cache_size; i++) {
        if (t->token_cache[i].prompt &&
            t->token_cache[i].hash == text_hash &&
            strcmp(t->token_cache[i].prompt, text) == 0) {
            // Cache hit!
            *n_tokens = t->token_cache[i].n_tokens;
            memcpy(tokens, t->token_cache[i].tokens, (*n_tokens) * sizeof(int));
            return 1;
        }
    }
    return 0;
}

// Add encoded result to cache
static void add_to_token_cache(Tokenizer *t, char *text, int *tokens, int n_tokens) {
    int idx = t->cache_index % t->cache_size;
    
    // Free old entry
    if (t->token_cache[idx].prompt) free(t->token_cache[idx].prompt);
    if (t->token_cache[idx].tokens) free(t->token_cache[idx].tokens);
    
    // Add new entry
    t->token_cache[idx].prompt = strdup(text);
    t->token_cache[idx].tokens = (int *)malloc(n_tokens * sizeof(int));
    memcpy(t->token_cache[idx].tokens, tokens, n_tokens * sizeof(int));
    t->token_cache[idx].n_tokens = n_tokens;
    t->token_cache[idx].hash = hash_string(text);
    
    t->cache_index++;
}

// Look up merge pair in cache
static int lookup_merge_cache(Tokenizer *t, int tok1, int tok2, int *merged_id, float *score) {
    // Simple linear search for small cache - could use hash for larger caches
    for (int i = 0; i < t->merge_cache_size && i < MERGE_CACHE_SIZE; i++) {
        if (t->merge_cache[i].token1 == tok1 && t->merge_cache[i].token2 == tok2) {
            *merged_id = t->merge_cache[i].merged_id;
            *score = t->merge_cache[i].score;
            return 1;
        }
    }
    return 0;
}

// Add merge pair to cache
static void add_merge_cache(Tokenizer *t, int tok1, int tok2, int merged_id, float score) {
    if (t->merge_cache_size < MERGE_CACHE_SIZE) {
        int idx = t->merge_cache_size++;
        t->merge_cache[idx].token1 = tok1;
        t->merge_cache[idx].token2 = tok2;
        t->merge_cache[idx].merged_id = merged_id;
        t->merge_cache[idx].score = score;
    }
}

static void encode(Tokenizer *t, char *text, int *tokens, int *n_tokens) {
    // encode the string text (input) into an upper-bound preallocated tokens[] array
    
    // Check cache first
    if (check_token_cache(t, text, tokens, n_tokens)) {
        return;
    }

    // Pre-allocate buffer once with proper size
    size_t buffer_size = t->max_token_length * 2 + 3;
    char *str_buffer = malloc(buffer_size * sizeof(char));
    char special_token[64 + 1];

    // start at 0 tokens
    *n_tokens = 0;

    // process the raw (UTF-8) byte sequence of the input string
    for (char *c = text; *c != 0; c++) {
        int id, found_special_token = 0;

        // set the buffer to the current byte
        str_buffer[0] = *c;
        str_buffer[1] = 0;

        // special tokens begin with < and end with >. If we find a substring beginning with <
        // and ending with > and there's a token in the vocab for it, use that instead of parsing into
        // shorter tokens
        if (*c == '<') {
          int end_of_token_pos = -1;
          found_special_token = 0;
          for (int k = 0; c[k] != 0 && k < 64; k++) {
              if (c[k] == '>') {
                  end_of_token_pos = k;
                  break;
              }
          }

          if (end_of_token_pos != -1) {
              memcpy(special_token, c, end_of_token_pos + 1);
              special_token[end_of_token_pos + 1] = 0;

              id = str_lookup_fast(special_token, t);
              if (id == -1) id = str_lookup(special_token, t->vocab, t->vocab_size);
              if (id != -1) {
                  c += end_of_token_pos;
                  found_special_token = 1;
              }
          }
        }

        // not a special token, just look up the single character
        if (!found_special_token) {
            id = str_lookup_fast(str_buffer, t);
            if (id == -1) id = str_lookup(str_buffer, t->vocab, t->vocab_size);
        }

        if (id != -1) {
            // we found this codepoint in vocab, add it as a token
            tokens[(*n_tokens)++] = id;
        } else {
            printf("Warning: unknown character code point %d in input, skipping.\n", *str_buffer);
            (*n_tokens)++;
        }
    }

    // merge the best consecutive pair each iteration, with optimized lookup and caching
    while (1) {
        float best_score = -1e10;
        int best_id = -1;
        int best_idx = -1;

        for (int i = 0; i < (*n_tokens - 1); i++) {
            int tok1 = tokens[i];
            int tok2 = tokens[i + 1];
            int cached_id;
            float cached_score;
            
            // Try cache lookup first
            if (lookup_merge_cache(t, tok1, tok2, &cached_id, &cached_score)) {
                if (cached_score > best_score) {
                    best_score = cached_score;
                    best_id = cached_id;
                    best_idx = i;
                }
            } else {
                // Not in cache, do full lookup
                const char *s1 = t->vocab[tok1];
                const char *s2 = t->vocab[tok2];
                size_t len1 = strlen(s1);
                size_t len2 = strlen(s2);
                
                // Use optimized string concatenation
                if (len1 + len2 < buffer_size) {
                    memcpy(str_buffer, s1, len1);
                    memcpy(str_buffer + len1, s2, len2);
                    str_buffer[len1 + len2] = 0;
                    
                    int id = str_lookup_fast(str_buffer, t);
                    if (id == -1) id = str_lookup(str_buffer, t->vocab, t->vocab_size);

                    if (id != -1) {
                        float score = t->merge_scores[id];
                        // Add to cache
                        add_merge_cache(t, tok1, tok2, id, score);
                        
                        if (score > best_score) {
                            best_score = score;
                            best_id = id;
                            best_idx = i;
                        }
                    } else {
                        // Cache negative result
                        add_merge_cache(t, tok1, tok2, -1, -1e10);
                    }
                }
            }
        }

        if (best_idx == -1)
            break; // we couldn't find any more pairs to merge, so we're done

        // merge the consecutive pair (best_idx, best_idx+1) into new token best_id
        tokens[best_idx] = best_id;
        // delete token at position best_idx+1, shift the entire sequence back 1
        // Use memmove for potentially overlapping regions
        if (best_idx + 2 < *n_tokens) {
            memmove(&tokens[best_idx + 1], &tokens[best_idx + 2],
                    (*n_tokens - best_idx - 2) * sizeof(int));
        }

        (*n_tokens)--; // token length decreased
    }

    // Add to cache
    add_to_token_cache(t, text, tokens, *n_tokens);
}

// ----------------------------------------------------------------------------
// The Sampler, which takes logits and returns a sampled token
// sampling can be done in a few ways: greedy argmax, sampling, top-p sampling

typedef struct {
    float prob;
    int index;
} ProbIndex; // struct used when sorting probabilities during top-p sampling

typedef struct {
    int vocab_size;
    ProbIndex *probindex; // buffer used in top-p sampling
    float temperature;
    float topp;
    unsigned long long rng_state;
} Sampler;

static int sample_argmax(float *probabilities, int n) {
    // return the index that has the highest probability
    int max_i = 0;
    float max_p = probabilities[0];
    for (int i = 1; i < n; i++) {
        if (probabilities[i] > max_p) {
            max_i = i;
            max_p = probabilities[i];
        }
    }
    return max_i;
}

static int sample_mult(float *probabilities, int n, float coin) {
    // sample index from probabilities (they must sum to 1!)
    // coin is a random number in [0, 1), usually from random_f32()
    float cdf = 0;
    for (int i = 0; i < n; i++) {
        cdf += probabilities[i];
        if (coin < cdf)
            return i;
    }
    return n - 1; // in case of rounding errors
}

static int compare(const void *a, const void *b) {
    ProbIndex *a_ = (ProbIndex *) a;
    ProbIndex *b_ = (ProbIndex *) b;
    if (a_->prob > b_->prob) return -1;
    if (a_->prob < b_->prob) return 1;
    return 0;
}

static int sample_topp(float *probabilities, int n, float topp, ProbIndex *probindex, float coin) {
    // top-p sampling (or "nucleus sampling") samples from the smallest set of
    // tokens that exceed probability topp. This way we never sample tokens that
    // have very low probabilities and are less likely to go "off the rails".
    // coin is a random number in [0, 1), usually from random_f32()

    int n0 = 0;
    // quicksort indices in descending order of probabilities
    // values smaller than (1 - topp) / (n - 1) cannot be part of the result
    // so for efficiency we crop these out as candidates before sorting
    const float cutoff = (1.0f - topp) / (n - 1);
    for (int i = 0; i < n; i++) {
        if (probabilities[i] >= cutoff) {
            probindex[n0].index = i;
            probindex[n0].prob = probabilities[i];
            n0++;
        }
    }
    qsort(probindex, n0, sizeof(ProbIndex), compare);

    // truncate the list where cumulative probability exceeds topp
    float cumulative_prob = 0;
    int last_idx = n0 - 1; // in case of rounding errors consider all elements
    for (int i = 0; i < n0; i++) {
        cumulative_prob += probindex[i].prob;
        if (cumulative_prob > topp) {
            last_idx = i;
            break; // we've exceeded topp by including last_idx
        }
    }

    // sample from the truncated list
    float r = coin * cumulative_prob;
    float cdf = 0;
    for (int i = 0; i <= last_idx; i++) {
        cdf += probindex[i].prob;
        if (r < cdf)
            return probindex[i].index;
    }
    return probindex[last_idx].index; // in case of rounding errors
}

static void build_sampler(Sampler *sampler, int vocab_size, float temperature, float topp, unsigned long long rng_seed) {
    sampler->vocab_size = vocab_size;
    sampler->temperature = temperature;
    sampler->topp = topp;
    sampler->rng_state = rng_seed;
    // buffer only used with nucleus sampling; may not need but it's ~small
    sampler->probindex = malloc(sampler->vocab_size * sizeof(ProbIndex));
}

static void free_sampler(Sampler *sampler) {
    free(sampler->probindex);
}

static unsigned int random_u32(unsigned long long *state) {
    // xorshift rng: https://en.wikipedia.org/wiki/Xorshift#xorshift.2A
    *state ^= *state >> 12;
    *state ^= *state << 25;
    *state ^= *state >> 27;
    return (*state * 0x2545F4914F6CDD1Dull) >> 32;
}
static float random_f32(unsigned long long *state) { // random float32 in [0,1)
    return (random_u32(state) >> 8) / 16777216.0f;
}

static int sample(Sampler *sampler, float *logits) {
    // sample the token given the logits and some hyperparameters
    if (sampler->temperature == 0) {
        // greedy argmax sampling: take the token with the highest probability
        return sample_argmax(logits, sampler->vocab_size);
    } else {
        // apply the temperature to the logits
        for (int q = 0; q < sampler->vocab_size; q++) { logits[q] /= sampler->temperature; }
        // apply softmax to the logits to get the probabilities for next token
        softmax(logits, sampler->vocab_size);
        // flip a (float) coin (this is our source of entropy for sampling)
        float coin = random_f32(&sampler->rng_state);
        // we sample from this distribution to get the next token
        if (sampler->topp <= 0 || sampler->topp >= 1) {
            // simply sample from the predicted probability distribution
            return sample_mult(logits, sampler->vocab_size, coin);
        } else {
            // top-p (nucleus) sampling, clamping the least likely tokens to zero
            return sample_topp(logits, sampler->vocab_size, sampler->topp, sampler->probindex, coin);
        }
    }
}

// ----------------------------------------------------------------------------
// generation loop

static void generate(Transformer *transformer, Tokenizer *tokenizer, Sampler *sampler, char *prompt) {
    char *empty_prompt = "";
    if (prompt == NULL) { prompt = empty_prompt; }

    // encode the (string) prompt into tokens sequence
    // Pre-allocate with estimated size to avoid reallocation
    size_t prompt_len = strlen(prompt);
    int estimated_tokens = prompt_len / 2 + 10; // Rough estimate: 1 token per 2 chars
    int *prompt_tokens = (int*)malloc(estimated_tokens * sizeof(int));
    int num_prompt_tokens = 0;
    
    encode(tokenizer, prompt, prompt_tokens, &num_prompt_tokens);
    if (num_prompt_tokens < 1) {
        fprintf(stderr, "Please provide a prompt using -i <string> on the command line.\n");
        free(prompt_tokens);
        exit(EXIT_FAILURE);
    }

    // start the main loop
    int next;        // will store the next token in the sequence
    int token = prompt_tokens[0]; // kick off with the first token in the prompt
    int pos = 0;     // position in the sequence

    while (pos < transformer->config.seq_len) {
        // forward the transformer to get logits for the next token
        float *logits = forward(transformer, token, pos);

        // advance the state state machine
        if (pos < num_prompt_tokens - 1) {
            // if we are still processing the input prompt, force the next prompt token
            next = prompt_tokens[pos + 1];
        } else {
            // otherwise sample the next token from the logits
            next = sample(sampler, logits);
        }
        pos++;

        // print the token as string, decode it with the Tokenizer object
        printf("%s", decode(tokenizer, token));
        fflush(stdout);
        token = next;

        // data-dependent terminating condition: the BOS token delimits sequences
        if (pos >= num_prompt_tokens && (next == tokenizer->bos_token_id || next == tokenizer->eos_token_id))
            break;
    }
    printf("\n");
    free(prompt_tokens);
}

static void read_stdin(const char *guide, char *buffer, size_t bufsize) {
    // read a line from stdin, up to but not including \n
    printf("%s", guide);
    fflush(stdout);
    if (fgets(buffer, bufsize, stdin) != NULL) {
        size_t len = strlen(buffer);
        if (len > 0 && buffer[len - 1] == '\n')
            buffer[len - 1] = 0; // strip newline
    }
}

// ----------------------------------------------------------------------------
// chat loop

static void chat(Transformer *transformer, Tokenizer *tokenizer, Sampler *sampler, char *cli_user_prompt, char *system_prompt) {
    // buffers for reading the system prompt and user prompt from stdin
    char user_prompt[PROMPT_BUFFER_SIZE];
    char rendered_prompt[PROMPT_BUFFER_SIZE];
    int num_prompt_tokens = 0;
    int *prompt_tokens = (int *)malloc(PROMPT_BUFFER_SIZE * sizeof(int));

    // start the main loop
    int user_turn = 1; // user starts
    int next;        // will store the next token in the sequence
    int token;       // stores the current token to feed into the transformer
    int pos = 0;     // position in the sequence

    while (1) {
        // if context window is exceeded, clear it
        if (pos >= transformer->config.seq_len) {
            printf("\n(context window full, clearing)\n");
            fflush(stdout);
            user_turn = 1;
            pos = 0;
        }

        // when it is the user's turn to contribute tokens to the dialog...
        if (user_turn) {
            // get the user prompt
            if (cli_user_prompt != NULL) {
                // user prompt for position 0 was passed in, use it
                if (pos > 0)
                    break;
                strcpy(user_prompt, cli_user_prompt);
            } else {
                // otherwise get user prompt from stdin
                read_stdin("\n> ", user_prompt, sizeof(user_prompt));
                // terminate if user enters a blank prompt
                if (!user_prompt[0])
                    break;
            }

            // render user/system prompts into the Qwen3 prompt template schema
            if (pos == 0 && system_prompt)
                sprintf(rendered_prompt, tokenizer->system_prompt_template, system_prompt, user_prompt);
            else
                sprintf(rendered_prompt, tokenizer->prompt_template, user_prompt);

            // encode the rendered prompt into tokens
            encode(tokenizer, rendered_prompt, prompt_tokens, &num_prompt_tokens);
            pos = 0; // reset the user index
            user_turn = 0;
        }

        // determine the token to pass into the transformer next
        if (pos < num_prompt_tokens) {
            // if we are still processing the input prompt, force the next prompt token
            token = prompt_tokens[pos];
        } else {
            // otherwise use the next token sampled from previous turn
            token = next;
        }

        // forward the transformer to get logits for the next token
        float *logits = forward(transformer, token, pos++);
        next = sample(sampler, logits);

        // assistant is responding
        if (pos >= num_prompt_tokens) {
            if (token == tokenizer->bos_token_id || token == tokenizer->eos_token_id) {
                // EOS token ends the assistant turn
                printf("\n");
                user_turn = 1;
            } else if (next != tokenizer->bos_token_id && next != tokenizer->eos_token_id) {
                printf("%s", decode(tokenizer, next));
                fflush(stdout);
            }
        }
    }
    free(prompt_tokens);
}

// ----------------------------------------------------------------------------
// CLI

static void error_usage() {
    fprintf(stderr, "Usage:   runq <checkpoint> [options]\n");
    fprintf(stderr, "Example: runq Qwen3-4B.bin -r 1\n");
    fprintf(stderr, "Options:\n");
    fprintf(stderr, "  -t <float>  temperature in [0,inf], default 1.0\n");
    fprintf(stderr, "  -p <float>  p value in top-p (nucleus) sampling in [0,1], default 0.9\n");
    fprintf(stderr, "  -s <int>    random seed, default time(NULL)\n");
    fprintf(stderr, "  -c <int>    context window size, 0 (default) = max_seq_len\n");
    fprintf(stderr, "  -m <string> mode: generate|chat, default: chat\n");
    fprintf(stderr, "  -i <string> input prompt\n");
    fprintf(stderr, "  -y <string> system prompt in chat mode, default is none\n");
    fprintf(stderr, "  -r <int>    reasoning mode, 0 (default) = no thinking, 1 = thinking\n");
    fprintf(stderr, "  -j <int>    OpenMP threads for inference (requires OpenMP build)\n");
    exit(EXIT_FAILURE);
}


// ----------------------------------------------------------------------------
// Swift-friendly Qwen3 summary C API

#include <errno.h>
#include <stdarg.h>

struct SherpaOnnxQwen3Summary {
    Transformer transformer;
    Tokenizer tokenizer;
    int has_transformer;
    int has_tokenizer;
    int default_max_new_tokens;
    float default_temperature;
    float default_top_p;
    unsigned long long default_seed;
    int num_threads;
    int debug;
    volatile int cancelled;
    char *last_error;
};

static char *qwen3_strdup(const char *s) {
    if (!s) return NULL;
    size_t n = strlen(s);
    char *p = (char *)malloc(n + 1);
    if (!p) return NULL;
    memcpy(p, s, n + 1);
    return p;
}

static void qwen3_set_error(SherpaOnnxQwen3Summary *s, const char *fmt, ...) {
    if (!s) return;
    free(s->last_error);
    s->last_error = NULL;

    va_list ap;
    va_start(ap, fmt);
    va_list ap2;
    va_copy(ap2, ap);
    int n = vsnprintf(NULL, 0, fmt, ap);
    va_end(ap);
    if (n < 0) {
        va_end(ap2);
        s->last_error = qwen3_strdup("unknown qwen3 summary error");
        return;
    }

    s->last_error = (char *)malloc((size_t)n + 1);
    if (!s->last_error) {
        va_end(ap2);
        return;
    }
    vsnprintf(s->last_error, (size_t)n + 1, fmt, ap2);
    va_end(ap2);
}

static int qwen3_file_exists(const char *path) {
    if (!path || !path[0]) return 0;
    FILE *f = fopen(path, "rb");
    if (!f) return 0;
    fclose(f);
    return 1;
}

static char *qwen3_concat2(const char *a, const char *b) {
    size_t na = a ? strlen(a) : 0;
    size_t nb = b ? strlen(b) : 0;
    char *p = (char *)malloc(na + nb + 1);
    if (!p) return NULL;
    if (na) memcpy(p, a, na);
    if (nb) memcpy(p + na, b, nb);
    p[na + nb] = 0;
    return p;
}

static char *qwen3_make_user_prompt(const SherpaOnnxQwen3SummaryRequest *request) {
    const char *instruction = request->instruction ? request->instruction : "";
    const char *text = request->text ? request->text : "";
    size_t ni = strlen(instruction);
    size_t nt = strlen(text);
    size_t sep = (ni && nt) ? 1 : 0;
    char *p = (char *)malloc(ni + sep + nt + 1);
    if (!p) return NULL;
    size_t pos = 0;
    if (ni) { memcpy(p + pos, instruction, ni); pos += ni; }
    if (sep) p[pos++] = '\n';
    if (nt) { memcpy(p + pos, text, nt); pos += nt; }
    p[pos] = 0;
    return p;
}

static char *qwen3_render_prompt(Tokenizer *tokenizer, const SherpaOnnxQwen3SummaryRequest *request) {
    char *user_prompt = qwen3_make_user_prompt(request);
    if (!user_prompt) return NULL;

    const char *system_prompt = request->system_prompt ? request->system_prompt : "";
    const char *templ = system_prompt[0] ? tokenizer->system_prompt_template : tokenizer->prompt_template;
    int n = 0;
    if (system_prompt[0]) {
        n = snprintf(NULL, 0, templ, system_prompt, user_prompt);
    } else {
        n = snprintf(NULL, 0, templ, user_prompt);
    }
    if (n < 0) {
        free(user_prompt);
        return NULL;
    }

    char *rendered = (char *)malloc((size_t)n + 1);
    if (!rendered) {
        free(user_prompt);
        return NULL;
    }
    if (system_prompt[0]) {
        snprintf(rendered, (size_t)n + 1, templ, system_prompt, user_prompt);
    } else {
        snprintf(rendered, (size_t)n + 1, templ, user_prompt);
    }

    free(user_prompt);
    return rendered;
}

static int qwen3_append(char **buf, size_t *len, size_t *cap, const char *piece) {
    if (!piece || !piece[0]) return 1;
    size_t n = strlen(piece);
    if (*len + n + 1 > *cap) {
        size_t new_cap = *cap ? *cap : 256;
        while (*len + n + 1 > new_cap) new_cap *= 2;
        char *p = (char *)realloc(*buf, new_cap);
        if (!p) return 0;
        *buf = p;
        *cap = new_cap;
    }
    memcpy(*buf + *len, piece, n);
    *len += n;
    (*buf)[*len] = 0;
    return 1;
}

static int qwen3_has_suffix(const char *s, size_t len, const char *suffix) {
    size_t n = suffix ? strlen(suffix) : 0;
    return n > 0 && len >= n && memcmp(s + len - n, suffix, n) == 0;
}

static int qwen3_summary_text_looks_complete(const char *s) {
    if (!s) return 0;
    size_t len = strlen(s);
    while (len > 0) {
        unsigned char c = (unsigned char)s[len - 1];
        if (c == ' ' || c == '\n' || c == '\r' || c == '\t') {
            --len;
        } else {
            break;
        }
    }
    if (len == 0) return 0;

    static const char *kCompleteSuffixes[] = {
        "。", "！", "？", ".", "!", "?",
        "。」", "！」", "？」", ".\"", "!\"", "?\"",
        "。』", "！』", "？』", ".'", "!'", "?'"
    };
    for (size_t i = 0; i < sizeof(kCompleteSuffixes) / sizeof(kCompleteSuffixes[0]); ++i) {
        if (qwen3_has_suffix(s, len, kCompleteSuffixes[i])) return 1;
    }
    return 0;
}

static const SherpaOnnxQwen3SummaryResult *qwen3_make_result(
        char *text, int32_t finish_reason, int32_t prompt_tokens,
        int32_t generated_tokens, int32_t error_code,
        const char *error_message, double elapsed_ms) {
    SherpaOnnxQwen3SummaryResult *r =
        (SherpaOnnxQwen3SummaryResult *)calloc(1, sizeof(*r));
    if (!r) {
        free(text);
        return NULL;
    }
    r->text = text ? text : qwen3_strdup("");
    r->finish_reason = finish_reason;
    r->prompt_tokens = prompt_tokens;
    r->generated_tokens = generated_tokens;
    r->error_code = error_code;
    r->error_message = qwen3_strdup(error_message ? error_message : "");
    r->elapsed_ms = elapsed_ms;
    return r;
}

static double qwen3_elapsed_ms(struct timespec start, struct timespec end) {
    return (double)(end.tv_sec - start.tv_sec) * 1000.0 +
           (double)(end.tv_nsec - start.tv_nsec) / 1000000.0;
}

const SherpaOnnxQwen3Summary *SherpaOnnxCreateQwen3Summary(
        const SherpaOnnxQwen3SummaryConfig *config) {
    if (!config || !config->model_path || !config->model_path[0]) return NULL;
    if (!qwen3_file_exists(config->model_path)) return NULL;

    char *tokenizer_path = NULL;
    if (config->tokenizer_path && config->tokenizer_path[0]) {
        tokenizer_path = qwen3_strdup(config->tokenizer_path);
    } else {
        tokenizer_path = qwen3_concat2(config->model_path, ".tokenizer");
    }
    if (!tokenizer_path) return NULL;
    if (!qwen3_file_exists(tokenizer_path)) {
        free(tokenizer_path);
        return NULL;
    }

    SherpaOnnxQwen3Summary *s = (SherpaOnnxQwen3Summary *)calloc(1, sizeof(*s));
    if (!s) {
        free(tokenizer_path);
        return NULL;
    }

    s->default_max_new_tokens = config->max_new_tokens > 0 ? config->max_new_tokens : 512;
    s->default_temperature = config->temperature >= 0.0f ? config->temperature : 0.2f;
    s->default_top_p = (config->top_p > 0.0f && config->top_p <= 1.0f) ? config->top_p : 0.9f;
    s->default_seed = config->seed ? config->seed : (unsigned long long)time(NULL);
    s->num_threads = config->num_threads > 0 ? config->num_threads : 1;
    s->debug = config->debug;

#if defined(_OPENMP)
    if (s->num_threads > 0) omp_set_num_threads(s->num_threads);
#endif

    // runq.c derives template paths from model_path, so model/tokenizer/template
    // files should be colocated and use small.bin.template* naming.
    build_transformer(&s->transformer, (char *)config->model_path, config->context_length);
    s->transformer.thread_pool = qwen3_thread_pool_create(s->num_threads);
    s->has_transformer = 1;
    build_tokenizer(&s->tokenizer, (char *)config->model_path,
                    s->transformer.config.vocab_size, config->enable_thinking);
    s->has_tokenizer = 1;

    free(tokenizer_path);
    return s;
}

void SherpaOnnxDestroyQwen3Summary(const SherpaOnnxQwen3Summary *summary) {
    if (!summary) return;
    SherpaOnnxQwen3Summary *s = (SherpaOnnxQwen3Summary *)summary;
    if (s->has_tokenizer) free_tokenizer(&s->tokenizer);
    if (s->has_transformer) free_transformer(&s->transformer);
    free(s->last_error);
    free(s);
}

void SherpaOnnxQwen3SummaryReset(const SherpaOnnxQwen3Summary *summary) {
    if (!summary) return;
    SherpaOnnxQwen3Summary *s = (SherpaOnnxQwen3Summary *)summary;
    if (!s->has_transformer) return;
    free_run_state(&s->transformer.state);
    malloc_run_state(&s->transformer.state, &s->transformer.config);
    s->cancelled = 0;
}

void SherpaOnnxQwen3SummaryCancel(const SherpaOnnxQwen3Summary *summary) {
    if (!summary) return;
    ((SherpaOnnxQwen3Summary *)summary)->cancelled = 1;
}

const char *SherpaOnnxQwen3SummaryGetLastError(
        const SherpaOnnxQwen3Summary *summary) {
    if (!summary) return "Qwen3 summary handle is null";
    const SherpaOnnxQwen3Summary *s = summary;
    return s->last_error ? s->last_error : "";
}

const SherpaOnnxQwen3SummaryResult *SherpaOnnxQwen3SummaryGenerate(
        const SherpaOnnxQwen3Summary *summary,
        const SherpaOnnxQwen3SummaryRequest *request) {
    return SherpaOnnxQwen3SummaryGenerateWithCallback(summary, request, NULL, NULL);
}

static int qwen3_emit_progress(
        SherpaOnnxQwen3SummaryProgressCallback callback, void *user_data,
        int32_t phase, int32_t current, int32_t total, const char *piece) {
    if (!callback) return 0;
    return callback(phase, current, total, piece, user_data);
}

static const SherpaOnnxQwen3SummaryResult *qwen3_generate_internal(
        const SherpaOnnxQwen3Summary *summary,
        const SherpaOnnxQwen3SummaryRequest *request,
        SherpaOnnxQwen3SummaryCallback text_callback, void *text_user_data,
        SherpaOnnxQwen3SummaryProgressCallback progress_callback,
        void *progress_user_data) {
    if (!summary || !request || !request->text) {
        return qwen3_make_result(qwen3_strdup(""),
                                 SHERPA_ONNX_QWEN3_SUMMARY_FINISH_ERROR,
                                 0, 0,
                                 SHERPA_ONNX_QWEN3_SUMMARY_ERROR_INVALID_ARGUMENT,
                                 "invalid null argument", 0.0);
    }

    SherpaOnnxQwen3Summary *s = (SherpaOnnxQwen3Summary *)summary;
    s->cancelled = 0;
    qwen3_set_error(s, "");
    SherpaOnnxQwen3SummaryReset(summary);

#if defined(_OPENMP)
    if (s->num_threads > 0) omp_set_num_threads(s->num_threads);
#endif

    struct timespec start_time;
    struct timespec end_time;
    clock_gettime(CLOCK_MONOTONIC, &start_time);

    if (qwen3_emit_progress(progress_callback, progress_user_data,
                            SHERPA_ONNX_QWEN3_SUMMARY_PHASE_RENDER_PROMPT,
                            0, 0, NULL)) {
        clock_gettime(CLOCK_MONOTONIC, &end_time);
        return qwen3_make_result(qwen3_strdup(""),
                                 SHERPA_ONNX_QWEN3_SUMMARY_FINISH_CANCELLED,
                                 0, 0, SHERPA_ONNX_QWEN3_SUMMARY_OK,
                                 SherpaOnnxQwen3SummaryGetLastError(summary),
                                 qwen3_elapsed_ms(start_time, end_time));
    }

    char *rendered = qwen3_render_prompt(&s->tokenizer, request);
    if (!rendered) {
        clock_gettime(CLOCK_MONOTONIC, &end_time);
        qwen3_set_error(s, "failed to render prompt");
        return qwen3_make_result(qwen3_strdup(""),
                                 SHERPA_ONNX_QWEN3_SUMMARY_FINISH_ERROR,
                                 0, 0,
                                 SHERPA_ONNX_QWEN3_SUMMARY_ERROR_PROMPT_RENDER_FAILED,
                                 SherpaOnnxQwen3SummaryGetLastError(summary),
                                 qwen3_elapsed_ms(start_time, end_time));
    }

    size_t prompt_bytes = strlen(rendered);
    int token_capacity = (int)prompt_bytes + 32;
    if (token_capacity < 64) token_capacity = 64;

    if (qwen3_emit_progress(progress_callback, progress_user_data,
                            SHERPA_ONNX_QWEN3_SUMMARY_PHASE_TOKENIZE,
                            0, token_capacity, NULL)) {
        free(rendered);
        clock_gettime(CLOCK_MONOTONIC, &end_time);
        return qwen3_make_result(qwen3_strdup(""),
                                 SHERPA_ONNX_QWEN3_SUMMARY_FINISH_CANCELLED,
                                 0, 0, SHERPA_ONNX_QWEN3_SUMMARY_OK,
                                 SherpaOnnxQwen3SummaryGetLastError(summary),
                                 qwen3_elapsed_ms(start_time, end_time));
    }

    int *prompt_tokens = (int *)calloc((size_t)token_capacity, sizeof(int));
    if (!prompt_tokens) {
        free(rendered);
        clock_gettime(CLOCK_MONOTONIC, &end_time);
        qwen3_set_error(s, "failed to allocate prompt token buffer");
        return qwen3_make_result(qwen3_strdup(""),
                                 SHERPA_ONNX_QWEN3_SUMMARY_FINISH_ERROR,
                                 0, 0,
                                 SHERPA_ONNX_QWEN3_SUMMARY_ERROR_OUT_OF_MEMORY,
                                 SherpaOnnxQwen3SummaryGetLastError(summary),
                                 qwen3_elapsed_ms(start_time, end_time));
    }

    int num_prompt_tokens = 0;
    encode(&s->tokenizer, rendered, prompt_tokens, &num_prompt_tokens);
    free(rendered);

    if (qwen3_emit_progress(progress_callback, progress_user_data,
                            SHERPA_ONNX_QWEN3_SUMMARY_PHASE_TOKENIZE,
                            num_prompt_tokens, s->transformer.config.seq_len,
                            NULL)) {
        free(prompt_tokens);
        clock_gettime(CLOCK_MONOTONIC, &end_time);
        return qwen3_make_result(qwen3_strdup(""),
                                 SHERPA_ONNX_QWEN3_SUMMARY_FINISH_CANCELLED,
                                 num_prompt_tokens, 0,
                                 SHERPA_ONNX_QWEN3_SUMMARY_OK,
                                 SherpaOnnxQwen3SummaryGetLastError(summary),
                                 qwen3_elapsed_ms(start_time, end_time));
    }

    if (num_prompt_tokens <= 0 || num_prompt_tokens >= s->transformer.config.seq_len) {
        free(prompt_tokens);
        clock_gettime(CLOCK_MONOTONIC, &end_time);
        qwen3_set_error(s, "prompt token count %d exceeds context length %d",
                        num_prompt_tokens, s->transformer.config.seq_len);
        return qwen3_make_result(qwen3_strdup(""),
                                 SHERPA_ONNX_QWEN3_SUMMARY_FINISH_ERROR,
                                 num_prompt_tokens, 0,
                                 SHERPA_ONNX_QWEN3_SUMMARY_ERROR_CONTEXT_OVERFLOW,
                                 SherpaOnnxQwen3SummaryGetLastError(summary),
                                 qwen3_elapsed_ms(start_time, end_time));
    }

    float temperature = request->temperature >= 0.0f ? request->temperature : s->default_temperature;
    float top_p = (request->top_p > 0.0f && request->top_p <= 1.0f) ? request->top_p : s->default_top_p;
    unsigned long long seed = request->seed ? request->seed : s->default_seed;
    int max_new_tokens = request->max_new_tokens > 0 ? request->max_new_tokens : s->default_max_new_tokens;
    int remaining_context = s->transformer.config.seq_len - num_prompt_tokens;
    if (remaining_context <= 0) {
        free(prompt_tokens);
        clock_gettime(CLOCK_MONOTONIC, &end_time);
        qwen3_set_error(s, "no context remaining for summary output: prompt tokens %d, context %d",
                        num_prompt_tokens, s->transformer.config.seq_len);
        return qwen3_make_result(qwen3_strdup(""),
                                 SHERPA_ONNX_QWEN3_SUMMARY_FINISH_ERROR,
                                 num_prompt_tokens, 0,
                                 SHERPA_ONNX_QWEN3_SUMMARY_ERROR_CONTEXT_OVERFLOW,
                                 SherpaOnnxQwen3SummaryGetLastError(summary),
                                 qwen3_elapsed_ms(start_time, end_time));
    }
    if (max_new_tokens <= 0) max_new_tokens = 512;
    if (max_new_tokens > remaining_context) max_new_tokens = remaining_context;
    const int initial_max_new_tokens = max_new_tokens;
    int auto_extend_limit = initial_max_new_tokens < 1024 ? 1024 : initial_max_new_tokens;
    if (auto_extend_limit > remaining_context) auto_extend_limit = remaining_context;

    Sampler sampler;
    build_sampler(&sampler, s->transformer.config.vocab_size, temperature, top_p, seed);

    char *out = NULL;
    size_t out_len = 0;
    size_t out_cap = 0;
    int generated = 0;
    int finish_reason = SHERPA_ONNX_QWEN3_SUMMARY_FINISH_MAX_TOKENS;
    int token = prompt_tokens[0];
    int next = token;
    int pos = 0;

    qwen3_emit_progress(progress_callback, progress_user_data,
                        SHERPA_ONNX_QWEN3_SUMMARY_PHASE_PREFILL,
                        0, num_prompt_tokens, NULL);

    while (pos < s->transformer.config.seq_len && generated < max_new_tokens) {
        if (s->cancelled) {
            finish_reason = SHERPA_ONNX_QWEN3_SUMMARY_FINISH_CANCELLED;
            break;
        }

        float *logits = forward(&s->transformer, token, pos);
        if (pos < num_prompt_tokens - 1) {
            next = prompt_tokens[pos + 1];
        } else {
            next = sample(&sampler, logits);
        }
        pos++;

        if (pos >= num_prompt_tokens) {
            if (next == s->tokenizer.bos_token_id || next == s->tokenizer.eos_token_id) {
                finish_reason = SHERPA_ONNX_QWEN3_SUMMARY_FINISH_EOS;
                break;
            }

            const char *piece = decode(&s->tokenizer, next);
            if (!qwen3_append(&out, &out_len, &out_cap, piece)) {
                finish_reason = SHERPA_ONNX_QWEN3_SUMMARY_FINISH_ERROR;
                qwen3_set_error(s, "failed to append generated text");
                break;
            }
            generated++;

            if (text_callback && piece && piece[0]) {
                int stop = text_callback(piece, text_user_data);
                if (stop) {
                    finish_reason = SHERPA_ONNX_QWEN3_SUMMARY_FINISH_CANCELLED;
                    break;
                }
            }

            if (progress_callback) {
                int stop = progress_callback(
                        SHERPA_ONNX_QWEN3_SUMMARY_PHASE_GENERATE,
                        generated, max_new_tokens, piece, progress_user_data);
                if (stop) {
                    finish_reason = SHERPA_ONNX_QWEN3_SUMMARY_FINISH_CANCELLED;
                    break;
                }
            }

            if (generated >= max_new_tokens && generated < auto_extend_limit &&
                !qwen3_summary_text_looks_complete(out)) {
                int old_limit = max_new_tokens;
                max_new_tokens += 128;
                if (max_new_tokens > auto_extend_limit) max_new_tokens = auto_extend_limit;
                if (s->debug) {
                    fprintf(stderr,
                            "[qwen3-summary] auto-extending output budget %d -> %d tokens\n",
                            old_limit, max_new_tokens);
                }
            }
        } else if (progress_callback &&
                   (pos == 1 || pos % 16 == 0 || pos == num_prompt_tokens - 1)) {
            int stop = progress_callback(
                    SHERPA_ONNX_QWEN3_SUMMARY_PHASE_PREFILL,
                    pos, num_prompt_tokens, NULL, progress_user_data);
            if (stop) {
                finish_reason = SHERPA_ONNX_QWEN3_SUMMARY_FINISH_CANCELLED;
                break;
            }
        }

        token = next;
    }

    if (!out) out = qwen3_strdup("");
    if (finish_reason == SHERPA_ONNX_QWEN3_SUMMARY_FINISH_ERROR &&
        !SherpaOnnxQwen3SummaryGetLastError(summary)[0]) {
        qwen3_set_error(s, "generation failed");
    }

    free_sampler(&sampler);
    free(prompt_tokens);
    clock_gettime(CLOCK_MONOTONIC, &end_time);

    qwen3_emit_progress(progress_callback, progress_user_data,
                        SHERPA_ONNX_QWEN3_SUMMARY_PHASE_FINISH,
                        generated, max_new_tokens, NULL);

    int error_code = finish_reason == SHERPA_ONNX_QWEN3_SUMMARY_FINISH_ERROR
                         ? SHERPA_ONNX_QWEN3_SUMMARY_ERROR_INTERNAL
                         : SHERPA_ONNX_QWEN3_SUMMARY_OK;
    return qwen3_make_result(out, finish_reason, num_prompt_tokens, generated,
                             error_code,
                             SherpaOnnxQwen3SummaryGetLastError(summary),
                             qwen3_elapsed_ms(start_time, end_time));
}

const SherpaOnnxQwen3SummaryResult *SherpaOnnxQwen3SummaryGenerateWithCallback(
        const SherpaOnnxQwen3Summary *summary,
        const SherpaOnnxQwen3SummaryRequest *request,
        SherpaOnnxQwen3SummaryCallback callback,
        void *user_data) {
    return qwen3_generate_internal(summary, request, callback, user_data,
                                   NULL, NULL);
}

const SherpaOnnxQwen3SummaryResult *
SherpaOnnxQwen3SummaryGenerateWithProgressCallback(
        const SherpaOnnxQwen3Summary *summary,
        const SherpaOnnxQwen3SummaryRequest *request,
        SherpaOnnxQwen3SummaryProgressCallback callback,
        void *user_data) {
    return qwen3_generate_internal(summary, request, NULL, NULL, callback,
                                   user_data);
}

void SherpaOnnxDestroyQwen3SummaryResult(
        const SherpaOnnxQwen3SummaryResult *result) {
    if (!result) return;
    SherpaOnnxQwen3SummaryResult *r = (SherpaOnnxQwen3SummaryResult *)result;
    free((void *)r->text);
    free((void *)r->error_message);
    free(r);
}
