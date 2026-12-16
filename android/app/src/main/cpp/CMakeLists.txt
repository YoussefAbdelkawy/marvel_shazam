cmake_minimum_required(VERSION 3.22.1)
project(marvelshazam C CXX)

# whisper.cpp (git submodule, pinned v1.9.5), built static into libmarvelshazam.so
set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
set(WHISPER_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(WHISPER_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(WHISPER_BUILD_SERVER OFF CACHE BOOL "" FORCE)
set(GGML_NATIVE OFF CACHE BOOL "" FORCE)
set(GGML_OPENMP OFF CACHE BOOL "" FORCE)
if (ANDROID_ABI STREQUAL "arm64-v8a")
    set(GGML_CPU_ARM_ARCH "armv8.2-a+fp16+dotprod" CACHE STRING "" FORCE)
elseif (ANDROID_ABI STREQUAL "x86_64")                  # emulator only (debug builds); without these whisper runs scalar
    foreach (f AVX AVX2 FMA F16C)
        set(GGML_${f} ON CACHE BOOL "" FORCE)
    endforeach ()
endif ()
# debug APKs too: AGP builds them with no -O, and ggml at -O0 never finishes a 5 s window on the emulator
add_compile_options(-O3)
add_subdirectory(whisper)

add_library(marvelshazam SHARED dense_search.cpp asr.cpp)
target_link_libraries(marvelshazam whisper log)
