CXX ?= clang++
UNAME_S := $(shell uname -s)
UNAME_M := $(shell uname -m)

BUILD_DIR := build
ENGINE_INC := -Iengine/include -Iengine/src
CXXFLAGS_COMMON := -std=c++20 -O3 -Wall -Wextra -fno-exceptions -fno-rtti

ifeq ($(TARGET),pi5)
  ARCH_FLAGS := -mcpu=cortex-a76 -march=armv8.2-a+dotprod+fp16
else ifeq ($(UNAME_S),Darwin)
  ifeq ($(UNAME_M),arm64)
    ARCH_FLAGS := -march=armv8.2-a+dotprod
  else
    ARCH_FLAGS :=
  endif
else
  ifeq ($(UNAME_M),aarch64)
    ARCH_FLAGS := -mcpu=native
  else
    ARCH_FLAGS :=
  endif
endif

ifeq ($(UNAME_S),Darwin)
  SHLIB_EXT := dylib
  SHLIB_FLAGS := -dynamiclib -fPIC
else
  SHLIB_EXT := so
  SHLIB_FLAGS := -shared -fPIC
endif

LIB_STATIC := $(BUILD_DIR)/libjaiwake.a
LIB_SHARED := $(BUILD_DIR)/libjaiwake.$(SHLIB_EXT)
TEST_KERNELS := $(BUILD_DIR)/test_kernels
BENCH_ENGINE := $(BUILD_DIR)/bench_engine
PYTHON := PYTHONPATH=. .venv/bin/python
PYTEST := PYTHONPATH=. .venv/bin/pytest

.PHONY: all engine test-kernels test-python test bench pi5 clean

all: engine

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/jaiwake.o: engine/src/jaiwake.cpp engine/include/jaiwake.h engine/src/*.hpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS_COMMON) $(ARCH_FLAGS) $(ENGINE_INC) -fPIC -c $< -o $@

$(LIB_STATIC): $(BUILD_DIR)/jaiwake.o
	ar rcs $@ $<

$(LIB_SHARED): $(BUILD_DIR)/jaiwake.o
	$(CXX) $(SHLIB_FLAGS) $< -o $@ -lm

$(TEST_KERNELS): engine/tests/test_kernels.cpp engine/src/*.hpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS_COMMON) $(ARCH_FLAGS) $(ENGINE_INC) $< -o $@ -lm

$(BENCH_ENGINE): engine/tests/bench_engine.cpp $(LIB_STATIC) engine/include/jaiwake.h | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS_COMMON) $(ARCH_FLAGS) $(ENGINE_INC) $< $(LIB_STATIC) -o $@ -lm

engine: $(LIB_STATIC) $(LIB_SHARED) $(TEST_KERNELS) $(BENCH_ENGINE)

pi5:
	$(MAKE) TARGET=pi5 CXX=g++ engine

test-kernels: $(TEST_KERNELS)
	./$(TEST_KERNELS)

test-python: $(LIB_SHARED)
	$(PYTEST)

test: test-kernels test-python

bench: $(BENCH_ENGINE)
	$(PYTHON) -c "from jaiwake.config import load_model_config; from jaiwake.models import Stage1StreamingModel, Stage2VerifierModel; from jaiwake.export import quantize_models_to_bundle, export_jaiw_file; import torch; torch.manual_seed(1337); cfg=load_model_config(); b=quantize_models_to_bundle(cfg, Stage1StreamingModel(cfg), Stage2VerifierModel(cfg)); n=export_jaiw_file(b, 'build/bench_v1.jaiw'); print(f'Exported build/bench_v1.jaiw ({n/1024:.1f} KB)')"
	./$(BENCH_ENGINE) build/bench_v1.jaiw 60

clean:
	rm -rf $(BUILD_DIR)
