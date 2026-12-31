cmake_minimum_required(VERSION 3.18)
project(sakuradou LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# TorchConfig.cmake in CUDA-enabled wheels probes the CUDA toolkit. Even though
# SakuraDou runs C++ inference on CPU, CMake needs a working CUDACXX when the
# installed PyTorch was built with CUDA. scripts/build_cpp.sh supplies it.
find_package(Torch REQUIRED)

add_executable(sakuradou_engine
  src/main.cpp
  src/rules.cpp
  src/auction.cpp
  src/features.cpp
  src/model.cpp
  src/search.cpp
  src/workers.cpp
)
target_include_directories(sakuradou_engine PRIVATE include)
target_compile_options(sakuradou_engine PRIVATE -O3 -Wall -Wextra -Wpedantic)
target_link_libraries(sakuradou_engine PRIVATE ${TORCH_LIBRARIES})
set_target_properties(sakuradou_engine PROPERTIES
  BUILD_RPATH "${TORCH_INSTALL_LIB}"
)

add_executable(sakuradou_rules_test
  tests/rules_test.cpp
  src/rules.cpp
)
target_include_directories(sakuradou_rules_test PRIVATE include)
target_compile_options(sakuradou_rules_test PRIVATE -O2 -Wall -Wextra -Wpedantic)

add_executable(sakuradou_auction_test
  tests/auction_test.cpp
  src/auction.cpp
  src/rules.cpp
)
target_include_directories(sakuradou_auction_test PRIVATE include)
target_compile_options(sakuradou_auction_test PRIVATE -O2 -Wall -Wextra -Wpedantic)

enable_testing()
add_test(NAME rules COMMAND sakuradou_rules_test)
add_test(NAME auction COMMAND sakuradou_auction_test)
