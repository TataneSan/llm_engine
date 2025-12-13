cmake_minimum_required(VERSION 3.20)
project(moteur_llm CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_library(moteur_engine
  src/engine/api.cpp
  src/engine/json.cpp
  src/engine/mapped_file.cpp
  src/engine/safetensors.cpp
  src/engine/proto_lite.cpp
  src/engine/tensor.cpp
  src/engine/thread_pool.cpp
  src/engine/matvec.cpp
  src/engine/tokenizer_gpt2_bpe.cpp
  src/engine/tokenizer_sentencepiece.cpp
  src/engine/gpt2.cpp
  src/engine/llama.cpp
  src/engine/sampling.cpp
)

find_package(Threads REQUIRED)

target_include_directories(moteur_engine
  PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_compile_options(moteur_engine PRIVATE
  -Wall -Wextra -Wpedantic
)

if (CMAKE_BUILD_TYPE STREQUAL "Release")
  target_compile_options(moteur_engine PRIVATE -O3)
endif()

add_executable(moteur src/main.cpp)
target_link_libraries(moteur PRIVATE moteur_engine)
target_link_libraries(moteur_engine PUBLIC Threads::Threads)
