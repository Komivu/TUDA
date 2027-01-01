# Verifies `cmake --install` produces a relocatable TUDA SDK consumable via
# `find_package(TUDA REQUIRED CONFIG)`.
# Required -D variables: BINARY_DIR, WORK_DIR, MOCK_PLUGIN, GENERATOR, ENGINE
if(NOT GENERATOR)
  set(GENERATOR "Ninja")
endif()

set(SDK_DIR "${WORK_DIR}/sdk")
set(APP_DIR "${WORK_DIR}/app")
set(APP_BUILD "${WORK_DIR}/app_build")
file(REMOVE_RECURSE "${WORK_DIR}")
file(MAKE_DIRECTORY "${APP_DIR}")

execute_process(
  COMMAND ${CMAKE_COMMAND} --install "${BINARY_DIR}" --prefix "${SDK_DIR}"
  RESULT_VARIABLE rc)
if(NOT rc EQUAL 0)
  message(FATAL_ERROR "cmake --install failed (${rc})")
endif()

foreach(p
  "${SDK_DIR}/share/licenses/TUDA/LICENSE"
  "${SDK_DIR}/bin/tuda-cc"
  "${SDK_DIR}/bin/tuda-pack"
  "${SDK_DIR}/bin/tuda-tune"
  "${SDK_DIR}/lib/libtuda_runtime.a"
  "${SDK_DIR}/include/tuda/tuda.h"
  "${SDK_DIR}/include/tuda/ops/ops.h"
  "${SDK_DIR}/include/tuda/runtime/pjrt.h"
  "${SDK_DIR}/share/tuda/python/tuda_torch.py"
  "${SDK_DIR}/share/tuda/tune/tpu_v6e.json"
  "${SDK_DIR}/lib/cmake/TUDA/TUDAConfig.cmake")
  if(NOT EXISTS "${p}")
    message(FATAL_ERROR "missing installed SDK artifact: ${p}")
  endif()
endforeach()

if(ENGINE AND NOT EXISTS "${SDK_DIR}/bin/tuda-engine")
  message(FATAL_ERROR "TUDA_INSTALL_ENGINE is on, but tuda-engine is not installed")
elseif(NOT ENGINE AND EXISTS "${SDK_DIR}/bin/tuda-engine")
  message(FATAL_ERROR "TUDA_INSTALL_ENGINE is off, but tuda-engine is installed")
endif()

file(WRITE "${APP_DIR}/CMakeLists.txt" [=[
cmake_minimum_required(VERSION 3.20)
project(tuda_sdk_consumer LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
find_package(TUDA REQUIRED CONFIG)
add_executable(consumer main.cpp)
target_link_libraries(consumer PRIVATE TUDA::runtime)
]=])

file(WRITE "${APP_DIR}/main.cpp" [=[
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <vector>
#include <tuda/pack/stablehlo_builder.h>
#include <tuda/runtime/pjrt.h>
#include <tuda/runtime/plan_executor.h>

int main() {
  const char* plugin_path = std::getenv("TUDA_PJRT_PLUGIN");
  if (!plugin_path || !*plugin_path) return 2;
  tuda::pack::BackendConfig cfg;
  cfg.body = "mock-body";
  tuda::pack::TensorType t{tuda::pack::DType::kF32, {4, 128}};
  std::string hlo = tuda::pack::StableHloCustomCallBuilder("sdk_add")
                        .AddOperand(t).AddOperand(t).AddResult(t)
                        .SetBackendConfig(cfg).Build();
  auto plugin = tuda::pjrt::Plugin::Load(plugin_path);
  auto client = tuda::pjrt::Client::Create(plugin);
  auto exe = client.Compile(hlo);
  std::vector<float> a(512, 1.5f), b(512, 2.5f);
  auto ba = client.FromHost(a.data(), PJRT_Buffer_Type_F32, {4, 128});
  auto bb = client.FromHost(b.data(), PJRT_Buffer_Type_F32, {4, 128});
  auto pending = exe.ExecuteAsync({&ba, &bb});
  auto outs = pending.Wait();
  auto z = outs[0].ToHostAs<float>();
  for (float v : z) if (std::fabs(v - 4.0f) > 1e-6f) return 1;

  // A streamed weight is loaded on another thread, which needs Threads to link.
  namespace plan = tuda::plan;
  plan::Program p("sdk_plan");
  int add = p.AddKind("sdk_add", [&](tuda::runtime::Graph& g, const std::vector<tuda::runtime::Value>& in) {
    return g.Call(hlo, in);
  });
  int x = p.Input("tensor<4x128xf32>");
  p.Output(p.Stage(add, {x, p.Weights({"tensor<4x128xf32>"})[0]})[0]);
  plan::WeightStore weights([&](int) {
    std::vector<tuda::pjrt::Buffer> unit;
    unit.push_back(client.FromHost(b.data(), PJRT_Buffer_Type_F32, {4, 128}));
    return unit;
  });
  plan::Executor stream(client, p, plan::MakePlan(p, 1, /*resident_units=*/0), &weights);
  for (float v : stream.Run({&ba}).at(0).ToHostAs<float>()) if (std::fabs(v - 4.0f) > 1e-6f) return 1;
  std::cout << "PASS: sdk_cmake_consumer\n";
  return 0;
}
]=])

execute_process(
  COMMAND ${CMAKE_COMMAND} -S "${APP_DIR}" -B "${APP_BUILD}" -G "${GENERATOR}"
          "-DCMAKE_CXX_COMPILER=${CMAKE_CXX_COMPILER}"
          "-DTUDA_DIR=${SDK_DIR}/lib/cmake/TUDA"
  RESULT_VARIABLE rc)
if(NOT rc EQUAL 0)
  message(FATAL_ERROR "consumer configure failed (${rc})")
endif()

execute_process(
  COMMAND ${CMAKE_COMMAND} --build "${APP_BUILD}"
  RESULT_VARIABLE rc)
if(NOT rc EQUAL 0)
  message(FATAL_ERROR "consumer build failed (${rc})")
endif()

set(ENV{TUDA_PJRT_PLUGIN} "${MOCK_PLUGIN}")
execute_process(
  COMMAND "${APP_BUILD}/consumer"
  OUTPUT_VARIABLE out ERROR_VARIABLE err
  RESULT_VARIABLE rc)
if(NOT rc EQUAL 0)
  message(FATAL_ERROR "consumer run failed (${rc}): ${out}\n${err}")
endif()
if(NOT out MATCHES "PASS: sdk_cmake_consumer")
  message(FATAL_ERROR "unexpected consumer output: ${out}\n${err}")
endif()
message(STATUS "PASS: sdk.install.cmake_consumer")
