# Qwen3 Summary Module

This directory contains the first implementation phase of an independent C summary backend derived from `qwen3.c/runq.c`.

## What it provides

- A pure-C, library-style API in `qwen3-summary.h`
- A rewritten `runq.c` backend in `qwen3-summary.c` with no CLI `main()`
- Create / generate / streaming callback / cancel / reset / destroy functions
- Compatibility with manually bundled `small.bin`, `small.bin.tokenizer`, and `small.bin.template*` files

## Expected model file layout

The app or runner should provide colocated files such as:

```text
qwen3/
  small.bin
  small.bin.tokenizer
  small.bin.template
  small.bin.template.with-system
  small.bin.template.with-thinking
  small.bin.template.with-system-and-thinking
```

Passing `/path/to/qwen3/small.bin` is enough for this first phase; tokenizer and template paths are derived from the model path.

## C API example

Build from the repository root:

```bash
cmake -S . -B build-qwen3-summary \
  -DSHERPA_ONNX_ENABLE_QWEN3_SUMMARY=ON \
  -DSHERPA_ONNX_ENABLE_BINARY=ON \
  -DSHERPA_ONNX_BUILD_C_API_EXAMPLES=ON

cmake --build build-qwen3-summary --target qwen3-summary-c-api -j
```

Run:

```bash
./build-qwen3-summary/bin/qwen3-summary-c-api \
  /path/to/qwen3/small.bin \
  "今天會議討論第三季產品規劃，工程團隊本週完成重構。" \
  128
```

## Current limitations

This is the backend/API foundation. Swift service and UI replacement are intended as the next phase. The module still inherits some low-level loader behavior from `runq.c`; callers should validate model, tokenizer, and template files before creating the handle.
