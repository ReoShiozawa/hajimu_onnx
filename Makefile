HAJIMU ?= ../../../jp/nihongo
CXXFLAGS ?= -O2 -Wall -Wextra -std=c++17
TARGET := hajimu_onnx.hjp
SYSTEM := $(shell uname -s)
ifneq (,$(filter MINGW% MSYS% UCRT%,$(SYSTEM)))
SDK := .deps/onnxruntime-win-x64-1.23.2
LIB := $(SDK)/lib/onnxruntime.dll
# -static-libstdc++ alone still imports libwinpthread-1.dll.
ORT_LINK := -static
else ifeq ($(SYSTEM),Linux)
SDK := .deps/onnxruntime-linux-x64-1.23.2
LIB := $(SDK)/lib/libonnxruntime.so.1.23.2
ORT_LINK := $(LIB) -Wl,-rpath,'$$ORIGIN/$(SDK)/lib'
else ifeq ($(SYSTEM),Darwin)
SDK := .deps/onnxruntime-osx-arm64-1.23.2
LIB := $(SDK)/lib/libonnxruntime.1.23.2.dylib
ORT_LINK := $(LIB) -Wl,-rpath,@loader_path/$(SDK)/lib
SHA := b4d513ab2b26f088c66891dbbc1408166708773d7cc4163de7bdca0e9bbb7856
else
$(error Unsupported platform: $(SYSTEM))
endif
.PHONY: all test sdk
all: $(TARGET)
sdk: $(LIB)
ifeq ($(SYSTEM),Darwin)
$(LIB):
	mkdir -p .deps
	curl -fsSL --retry 3 https://github.com/microsoft/onnxruntime/releases/download/v1.23.2/$(notdir $(SDK)).tgz -o .deps/ort.tgz
	printf '%s  %s\n' $(SHA) .deps/ort.tgz | shasum -a 256 -c -
	tar -xzf .deps/ort.tgz -C .deps
endif
$(TARGET): plugin.cpp $(wildcard *.hpp *.h $(SDK)/include/*.h) Makefile $(LIB)
	$(CXX) $(CXXFLAGS) -I. -isystem $(SDK)/include -fPIC -shared plugin.cpp $(ORT_LINK) $(LDLIBS) -o $@
test: all
	python3 tests/regression.py "$(HAJIMU)"
	python3 tests/blend_range.py "$(HAJIMU)"
