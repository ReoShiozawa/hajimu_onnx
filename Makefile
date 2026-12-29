HAJIMU ?= ../../../jp/nihongo
CXXFLAGS ?= -O2 -Wall -Wextra -std=c++17
TARGET := hajimu_onnx.hjp
SDK := .deps/onnxruntime-osx-arm64-1.23.2
LIB := $(SDK)/lib/libonnxruntime.1.23.2.dylib
SHA := b4d513ab2b26f088c66891dbbc1408166708773d7cc4163de7bdca0e9bbb7856
.PHONY: all test sdk
all: $(TARGET)
sdk: $(LIB)
$(LIB):
	mkdir -p .deps
	curl -fsSL --retry 3 https://github.com/microsoft/onnxruntime/releases/download/v1.23.2/$(notdir $(SDK)).tgz -o .deps/ort.tgz
	printf '%s  %s\n' $(SHA) .deps/ort.tgz | shasum -a 256 -c -
	tar -xzf .deps/ort.tgz -C .deps
$(TARGET): plugin.cpp $(wildcard *.hpp *.h) Makefile $(LIB)
	$(CXX) $(CXXFLAGS) -I. -isystem $(SDK)/include -fPIC -shared plugin.cpp $(LIB) -Wl,-rpath,@loader_path/$(SDK)/lib $(LDLIBS) -o $@
test: all
	python3 tests/regression.py "$(HAJIMU)"
