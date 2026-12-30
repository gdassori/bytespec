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

test: all $(BUILD)/gguf-test
	"$(BUILD)/gguf-test"
