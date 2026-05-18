include_directories(${PROJECT_SOURCE_DIR})

find_package(Threads REQUIRED)

add_library(sherpa-onnx-qwen3-summary
  qwen3-summary.c
)

target_include_directories(sherpa-onnx-qwen3-summary PUBLIC ${PROJECT_SOURCE_DIR})
target_compile_features(sherpa-onnx-qwen3-summary PRIVATE c_std_11)
target_link_libraries(sherpa-onnx-qwen3-summary PUBLIC Threads::Threads)

if(APPLE)
  target_link_libraries(sherpa-onnx-qwen3-summary PUBLIC "-framework Accelerate")
endif()

if(NOT WIN32)
  target_link_libraries(sherpa-onnx-qwen3-summary PUBLIC m)
endif()

install(
  TARGETS
    sherpa-onnx-qwen3-summary
  DESTINATION
    lib
)

install(
  FILES
    qwen3-summary.h
  DESTINATION
    include/sherpa-onnx/qwen3-summary
)
