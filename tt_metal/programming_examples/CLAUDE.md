# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This directory contains **TT-Metalium programming examples** — reference implementations demonstrating how to program Tenstorrent Tensix AI accelerator hardware using the low-level Metalium API. These are C++ host programs that create and dispatch kernels to run on Tensix cores.

## Build Commands

All commands run from the repo root (`/home/pmakkar/winter-2026/tt-metal`):

```bash
# Build all programming examples
./build_metal.sh --build-programming-examples

# Build everything (metal + tests + examples)
./build_metal.sh --build-all

# Binaries go to: ./build/programming_examples/
# Example: ./build/programming_examples/metal_example_hello_world_compute_kernel
```

To run examples with kernel debug print output:
```bash
export TT_METAL_DPRINT_CORES=0,0
./build/programming_examples/metal_example_<name>
```

## Architecture: Three-Kernel Model

Every Tensix core runs up to 3 kernel types cooperating via circular buffers in L1 SRAM:

1. **Reader kernel** (Data Movement 0) — fetches data from DRAM via NoC, pushes into circular buffers
2. **Compute kernel** (UNPACK/MATH/PACK cores) — consumes input tiles, produces output tiles
3. **Writer kernel** (Data Movement 1) — drains output circular buffers, writes results to DRAM

Data flows: `DRAM → [Reader] → CB_in → [Compute] → CB_out → [Writer] → DRAM`

Native tile size is **32x32 elements**. All data movement and computation operates on tiles.

## Example Directory Convention

```
example_name/
├── CMakeLists.txt              # Defines metal_example_<name> target
├── example_name.cpp            # Host-side C++ (device setup, kernel dispatch)
├── example_name.md             # Documentation
└── kernels/
    ├── compute/*.cpp           # Compute kernels (UNPACK/MATH/PACK)
    └── dataflow/*.cpp          # Reader/writer kernels (DM0/DM1)
```

## Host Code Pattern

All examples follow this structure:

```cpp
#include <tt-metalium/host_api.hpp>
#include <tt-metalium/distributed.hpp>
using namespace tt::tt_metal;

// 1. Create mesh device and command queue
auto mesh_device = distributed::MeshDevice::create_unit_mesh(device_id);
distributed::MeshCommandQueue& cq = mesh_device->mesh_command_queue();
distributed::MeshCoordinateRange device_range(mesh_device->shape());

// 2. Create program and attach kernels
Program program = CreateProgram();
KernelHandle kid = CreateKernel(program, kernel_path, core_range, config);

// 3. Set up circular buffers between kernels
CircularBufferConfig cb_config = CircularBufferConfig(size, {{cb_index, data_format}})
    .set_page_size(cb_index, tile_size);
CreateCircularBuffer(program, core_range, cb_config);

// 4. Dispatch
distributed::MeshWorkload workload;
workload.add_program(device_range, std::move(program));
distributed::EnqueueMeshWorkload(cq, workload, false);
distributed::Finish(cq);
mesh_device->close();
```

## Adding a New Example

1. Create directory with the convention above
2. Add `CMakeLists.txt` linking against `TT::Metalium`:
   ```cmake
   cmake_minimum_required(VERSION 3.22...4.2)
   project(metal_example_<name>)
   add_executable(metal_example_<name>)
   target_sources(metal_example_<name> PRIVATE <name>.cpp)
   if(NOT TARGET TT::Metalium)
       find_package(TT-Metalium REQUIRED)
   endif()
   target_link_libraries(metal_example_<name> PUBLIC TT::Metalium)
   ```
3. Register in the parent `CMakeLists.txt` via `add_subdirectory()`
4. Kernel paths in host code use `OVERRIDE_KERNEL_PREFIX` macro for portability

## Key APIs and Types

- `CoreCoord{x, y}` / `CoreRange` — address Tensix cores on the grid
- `tt::CBIndex::c_0` through `c_31` — circular buffer indices
- `tt::DataFormat::Float16_b` (bfloat16) — common data format
- `ComputeConfig` / `DataMovementConfig` — kernel configuration
- Compile-time args: baked into kernel at compile; runtime args: set per-dispatch
- `TILE_HEIGHT` = `TILE_WIDTH` = 32

## Example Progression (simple → complex)

1. `hello_world_compute_kernel` — minimal kernel dispatch
2. `hello_world_datamovement_kernel` — reader/writer kernels
3. `add_2_integers_in_compute` — passing data through circular buffers
4. `eltwise_binary` / `eltwise_sfpu` — tile-based element-wise ops
5. `vecadd_multi_core` — multi-core parallelism
6. `matmul/matmul_single_core` → `matmul_multi_core` → `matmul_multicore_reuse` → `matmul_multicore_reuse_mcast` — increasingly optimized matmul
