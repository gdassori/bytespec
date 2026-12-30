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

$(BUILD)/bytespec-kernel-bench: src/gguf.cpp src/quant.cpp src/trit_dot_x86_64.S src/kernel_bench.cpp src/qwen4_config.cpp src/mtp_ingress.cpp include/bytespec/gguf.hpp include/bytespec/quant.hpp include/bytespec/qwen4_config.hpp include/bytespec/mtp_ingress.hpp | $(BUILD)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -pthread src/gguf.cpp src/quant.cpp src/trit_dot_x86_64.S src/kernel_bench.cpp src/qwen4_config.cpp src/mtp_ingress.cpp $(LDFLAGS) -o "$@"

$(BUILD)/qwen4-config-test: src/gguf.cpp src/qwen4_config.cpp tests/qwen4_config_test.cpp include/bytespec/gguf.hpp include/bytespec/qwen4_config.hpp | $(BUILD)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) src/gguf.cpp src/qwen4_config.cpp tests/qwen4_config_test.cpp $(LDFLAGS) -o "$@"

$(BUILD)/hc-test: src/gguf.cpp src/quant.cpp src/trit_dot_x86_64.S src/hc.cpp tests/hc_test.cpp include/bytespec/hc.hpp include/bytespec/quant.hpp include/bytespec/gguf.hpp include/bytespec/qwen4_config.hpp | $(BUILD)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) src/gguf.cpp src/quant.cpp src/trit_dot_x86_64.S src/hc.cpp tests/hc_test.cpp $(LDFLAGS) -o "$@"

$(BUILD)/mtp-hc-test: src/gguf.cpp src/quant.cpp src/trit_dot_x86_64.S src/hc.cpp src/mtp_hc.cpp tests/mtp_hc_test.cpp include/bytespec/mtp_hc.hpp include/bytespec/hc.hpp include/bytespec/quant.hpp include/bytespec/gguf.hpp include/bytespec/qwen4_config.hpp | $(BUILD)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) src/gguf.cpp src/quant.cpp src/trit_dot_x86_64.S src/hc.cpp src/mtp_hc.cpp tests/mtp_hc_test.cpp $(LDFLAGS) -o "$@"

$(BUILD)/mtp-qkv-test: src/gguf.cpp src/quant.cpp src/trit_dot_x86_64.S src/mtp_qkv.cpp tests/mtp_qkv_test.cpp include/bytespec/mtp_qkv.hpp include/bytespec/gguf.hpp include/bytespec/quant.hpp include/bytespec/qwen4_config.hpp | $(BUILD)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) src/gguf.cpp src/quant.cpp src/trit_dot_x86_64.S src/mtp_qkv.cpp tests/mtp_qkv_test.cpp $(LDFLAGS) -o "$@"
