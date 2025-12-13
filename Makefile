CXX ?= c++
CXXFLAGS ?= -std=c++20 -O3 -Iinclude -Wall -Wextra -Wpedantic -pthread

SRCS := \
  src/engine/api.cpp \
  src/main.cpp \
  src/engine/json.cpp \
  src/engine/mapped_file.cpp \
  src/engine/safetensors.cpp \
  src/engine/proto_lite.cpp \
  src/engine/tensor.cpp \
  src/engine/thread_pool.cpp \
  src/engine/matvec.cpp \
  src/engine/tokenizer_gpt2_bpe.cpp \
  src/engine/tokenizer_sentencepiece.cpp \
  src/engine/gpt2.cpp \
  src/engine/llama.cpp \
  src/engine/sampling.cpp

OBJS := $(SRCS:.cpp=.o)

all: moteur

moteur: $(OBJS)
	$(CXX) $(CXXFLAGS) -o $@ $(OBJS)

%.o: %.cpp
	$(CXX) $(CXXFLAGS) -c $< -o $@

clean:
	rm -f $(OBJS) moteur

.PHONY: all clean
