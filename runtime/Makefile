CXX ?= c++
BUILD ?= build
CPPFLAGS += -Iinclude
CXXFLAGS ?= -O2 -g
CXXFLAGS += -std=c++20 -Wall -Wextra -Wpedantic -Wconversion -Wsign-conversion -Werror

.PHONY: all test
all: $(BUILD)/bytespec-inspect

$(BUILD):
	mkdir -p "$@"

$(BUILD)/bytespec-inspect: src/gguf.cpp src/inspect.cpp include/bytespec/gguf.hpp | $(BUILD)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) src/gguf.cpp src/inspect.cpp $(LDFLAGS) -o "$@"

$(BUILD)/gguf-test: src/gguf.cpp tests/gguf_test.cpp include/bytespec/gguf.hpp | $(BUILD)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) src/gguf.cpp tests/gguf_test.cpp $(LDFLAGS) -o "$@"

test: all $(BUILD)/gguf-test $(BUILD)/quant-test $(BUILD)/qwen4-config-test $(BUILD)/hc-test $(BUILD)/mtp-hc-test $(BUILD)/mtp-qkv-test
	"$(BUILD)/gguf-test"
	"$(BUILD)/quant-test"
	"$(BUILD)/qwen4-config-test"
	"$(BUILD)/hc-test"
	"$(BUILD)/mtp-hc-test"
	"$(BUILD)/mtp-qkv-test"

$(BUILD)/quant-test: src/gguf.cpp src/quant.cpp src/trit_dot_x86_64.S tests/quant_test.cpp include/bytespec/gguf.hpp include/bytespec/quant.hpp | $(BUILD)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) src/gguf.cpp src/quant.cpp src/trit_dot_x86_64.S tests/quant_test.cpp $(LDFLAGS) -o "$@"

MATRIX := src/gguf.cpp src/quant.cpp src/trit_dot_x86_64.S src/infer_mat.cpp
MODEL := $(MATRIX) src/qwen4_config.cpp src/hc.cpp src/recurrent.cpp src/target_ffn.cpp src/decoder.cpp
HEADERS := $(wildcard include/bytespec/*.hpp)

ifeq ($(VULKAN),1)
CPPFLAGS += -DBYTESPEC_VULKAN -I$(BUILD)
VK_SOURCES := vulkan/device.cpp vulkan/target.cpp $(BUILD)/shaders.hpp
VK_LIBS ?= -lvulkan

$(BUILD)/%.spv: vulkan/%.comp vulkan/sequence.glsl | $(BUILD)
	glslangValidator -V --target-env vulkan1.1 -Ivulkan -o "$@" "$<"
	spirv-val --target-env vulkan1.1 "$@"

$(BUILD)/shaders.hpp: $(BUILD)/mat.spv $(BUILD)/ops.spv vulkan/embed.py
	python3 vulkan/embed.py $(filter %.spv,$^) > "$@.tmp"
	mv "$@.tmp" "$@"

$(BUILD)/vulkan-mat: $(MATRIX) vulkan/device.cpp tests/vulkan_mat.cpp $(HEADERS) $(BUILD)/shaders.hpp | $(BUILD)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(filter %.cpp %.S,$^) $(LDFLAGS) $(VK_LIBS) -o "$@"

$(BUILD)/vulkan-fixture: $(MODEL) $(VK_SOURCES) tests/vulkan_fixture.cpp $(HEADERS) | $(BUILD)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -fopenmp $(filter %.cpp %.S,$^) $(LDFLAGS) $(VK_LIBS) -o "$@"

.PHONY: vulkan-test
vulkan-test: $(BUILD)/vulkan-mat $(BUILD)/vulkan-fixture $(BUILD)/decoder-fixture
	"$(BUILD)/vulkan-mat"
	python3 tests/vulkan_stream.py "$(BUILD)/decoder-fixture" "$(BUILD)/vulkan-fixture"
endif

$(BUILD)/bytespec-kernel-bench: $(MODEL) $(VK_SOURCES) src/kernel_bench.cpp src/mtp_ingress.cpp $(HEADERS) | $(BUILD)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -pthread -fopenmp $(filter %.cpp %.S,$^) $(LDFLAGS) $(VK_LIBS) -o "$@"

$(BUILD)/recurrent-test: $(MATRIX) src/recurrent.cpp tests/recurrent_test.cpp $(HEADERS) | $(BUILD)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -fopenmp $(filter %.cpp %.S,$^) $(LDFLAGS) -o "$@"

$(BUILD)/target-ffn-test: $(MATRIX) src/target_ffn.cpp tests/target_ffn_test.cpp $(HEADERS) | $(BUILD)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -fopenmp $(filter %.cpp %.S,$^) $(LDFLAGS) -o "$@"

$(BUILD)/infer-mat-test: $(MATRIX) tests/infer_mat_test.cpp $(HEADERS) | $(BUILD)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -fopenmp $(filter %.cpp %.S,$^) $(LDFLAGS) -o "$@"

test: model-tests
.PHONY: model-tests
model-tests: $(BUILD)/recurrent-test $(BUILD)/target-ffn-test $(BUILD)/infer-mat-test
	"$(BUILD)/recurrent-test"
	"$(BUILD)/target-ffn-test"
	"$(BUILD)/infer-mat-test"

$(BUILD)/qwen4-config-test: src/gguf.cpp src/qwen4_config.cpp tests/qwen4_config_test.cpp include/bytespec/gguf.hpp include/bytespec/qwen4_config.hpp | $(BUILD)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) src/gguf.cpp src/qwen4_config.cpp tests/qwen4_config_test.cpp $(LDFLAGS) -o "$@"

$(BUILD)/hc-test: src/gguf.cpp src/quant.cpp src/trit_dot_x86_64.S src/hc.cpp tests/hc_test.cpp include/bytespec/hc.hpp include/bytespec/quant.hpp include/bytespec/gguf.hpp include/bytespec/qwen4_config.hpp | $(BUILD)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) src/gguf.cpp src/quant.cpp src/trit_dot_x86_64.S src/hc.cpp tests/hc_test.cpp $(LDFLAGS) -o "$@"

$(BUILD)/mtp-hc-test: src/gguf.cpp src/quant.cpp src/trit_dot_x86_64.S src/hc.cpp src/mtp_hc.cpp tests/mtp_hc_test.cpp include/bytespec/mtp_hc.hpp include/bytespec/hc.hpp include/bytespec/quant.hpp include/bytespec/gguf.hpp include/bytespec/qwen4_config.hpp | $(BUILD)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) src/gguf.cpp src/quant.cpp src/trit_dot_x86_64.S src/hc.cpp src/mtp_hc.cpp tests/mtp_hc_test.cpp $(LDFLAGS) -o "$@"

$(BUILD)/mtp-qkv-test: src/gguf.cpp src/quant.cpp src/trit_dot_x86_64.S src/mtp_qkv.cpp tests/mtp_qkv_test.cpp include/bytespec/mtp_qkv.hpp include/bytespec/gguf.hpp include/bytespec/quant.hpp include/bytespec/qwen4_config.hpp | $(BUILD)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) src/gguf.cpp src/quant.cpp src/trit_dot_x86_64.S src/mtp_qkv.cpp tests/mtp_qkv_test.cpp $(LDFLAGS) -o "$@"

$(BUILD)/projection-profile: $(MATRIX) tools/projection_profile.cpp $(HEADERS) | $(BUILD)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -fopenmp -DBYTESPEC_PAIR $(filter %.cpp %.S,$^) $(LDFLAGS) -o "$@"

$(BUILD)/decoder-fixture: $(MODEL) tests/decoder_fixture.cpp $(HEADERS) | $(BUILD)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -fopenmp $(filter %.cpp %.S,$^) $(LDFLAGS) -o "$@"
