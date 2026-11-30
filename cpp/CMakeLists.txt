cmake_minimum_required(VERSION 3.16)
project(tinyinfer CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)  # optimized build by default
endif()

# The engine, as a shared library Python can load (libtinyinfer.so)
add_library(tinyinfer SHARED src/tinyinfer.cpp)
target_include_directories(tinyinfer PUBLIC include)

# Small command-line tools
add_executable(ti_hello tools/hello.cpp)
target_link_libraries(ti_hello PRIVATE tinyinfer)