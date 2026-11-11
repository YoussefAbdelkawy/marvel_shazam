cmake_minimum_required(VERSION 3.22.1)
project(marvelshazam CXX)

add_library(marvelshazam SHARED jni_bridge.cpp dense_search.cpp)
target_compile_options(marvelshazam PRIVATE -O3)
target_link_libraries(marvelshazam log)
