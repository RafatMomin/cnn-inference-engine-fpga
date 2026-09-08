# cnn-inference-engine-fpga

A C++ CNN inference engine with a tiled, cache-aware convolution path and a fixed-point numeric
core, built to run unmodified on an x86 host or a Zynq FPGA (ZedBoard) through Vitis.

![C++](https://img.shields.io/badge/C%2B%2B-11-2563EB?style=flat-square&logo=cplusplus&logoColor=white)
![Vitis](https://img.shields.io/badge/Vitis-Zynq--7000-2563EB?style=flat-square)
![Target](https://img.shields.io/badge/Targets-x86%20%2F%20ZedBoard-2563EB?style=flat-square)

Built on top of the CprE 487/587 (Iowa State University) course ML framework (base build system
and `Model`/`Layer` abstractions by Matthew Dwyer). The tiled and threaded compute paths in
`src/layers/Convolutional.cpp`, the profiling harness, and the ZedBoard deployment are my work for
the course.

---

## What this is

The framework runs the same CNN through four selectable compute strategies per layer
(`Layer::InfType`): `NAIVE`, `THREADED`, `TILED`, and `SIMD`. The interesting one is `TILED`:

```cpp
// src/layers/Convolutional.cpp
const std::size_t Th = 8, Tw = 8;

for (std::size_t oh0=0; oh0<Ho; oh0+=Th) {
    for (std::size_t ow0=0; ow0<Wo; ow0+=Tw) {
        // ... compute an 8x8 block of output pixels, across all output
        // channels, before moving to the next block ...
```

Instead of sweeping the naive loop order (output channel, then row, then column), the convolution
is restructured to finish an 8×8 tile of output pixels — across all output channels — before
moving to the next tile. That keeps the input activations and weights needed for one tile resident
in cache for longer, instead of streaming through memory once per output channel.

Numeric values move through the pipeline as `fixed<I, F>` fixed-point types (`src/Fixed.h`), not
floats, so the same arithmetic maps cleanly onto both an x86 ALU and a resource-constrained FPGA
target.

## Architecture

```mermaid
flowchart TD
    IMG["Input image<br/>data/image_N.bin"] --> L0["Layer 0..10<br/>Conv / Pool / Dense (via Model)"]
    L0 -->|"InfType::NAIVE"| NAIVE["Naive loop order<br/>Convolutional::computeNaive"]
    L0 -->|"InfType::THREADED"| THR["std::thread pool<br/>Convolutional::computeThreaded"]
    L0 -->|"InfType::TILED"| TIL["8x8 output tiling<br/>Convolutional::computeTiled"]
    NAIVE --> OUT["Layer output"]
    THR --> OUT
    TIL --> OUT
    OUT --> PROF["ML::runProfiling()<br/>per-layer ms + CSV"]
    OUT -.same binary, no code changes.-> ZED["Zynq / ZedBoard<br/>via Vitis"]
    OUT -.-> X86["x86 host"]
```

## Build & run

**x86 host:**
```sh
make build          # builds ./build/ml
./build/ml          # runs ML::runProfiling() and prints per-layer timing
```

**Zynq / ZedBoard**, from the framework root:
```sh
./scripts/create_vitis -xsa_path path/to/hardware.xsa   # one-time Vitis workspace setup
./scripts/file_transfer_vitis                            # flash the file-transfer app, then
./scripts/upload_data                                    # push data/ onto the SD card
./scripts/flash_vitis                                    # build + flash the actual inference app
```
Full detail (including the file-transfer cURL API) is in `scripts/README.md`.

## Reproducing performance numbers

`ML::runProfiling()` (in `src/ML.cpp`) times each of the 11 layers with `std::chrono` on x86 or
`XTime_GetTime` on the Zynq target, after a warm-up pass, and prints both a human-readable table
and a `CSV_LAYER_FRACTIONS` block. As shipped, `profile_single_inference()` hardcodes
`Layer::InfType::NAIVE` — to compare against the tiled path, change that line to
`Layer::InfType::TILED`, rebuild, and re-run.

**No speedup number is reported in this README.** The repo has a raw `perf.data` capture from an
earlier profiling run, but no committed, human-readable report of what it measured, and the
`NAIVE` vs. `TILED` comparison above isn't wired up to run automatically. The honest next step is
to run both paths through `runProfiling()` back to back and commit the CSV output here — not to
repeat an old headline number that this repo can't currently reproduce on its own.

## Repository layout

```
cnn-inference-engine-fpga/
├── src/
│   ├── layers/
│   │   ├── Layer.h / Layer.cpp        Abstract layer interface (NAIVE/THREADED/TILED/SIMD)
│   │   ├── Convolutional.h / .cpp     Conv layer — naive, threaded, and 8x8-tiled compute paths
│   │   ├── Dense.h, MaxPooling.h, Softmax.h
│   ├── Model.h / Model.cpp            Loads a layer stack, dispatches inference by InfType
│   ├── Fixed.h                        Fixed-point numeric type used throughout the pipeline
│   ├── ML.cpp                         Entry point + profiling harness (runProfiling)
│   └── Utils.h / Utils.cpp            Logging, Timer, path helpers
├── data/
│   ├── image_0.bin, image_1.bin, image_2.bin    Sample inputs
│   └── model/                          Conv/dense weights and biases
├── scripts/                            Vitis workspace + ZedBoard flashing scripts
└── Makefile                             x86 build (make build / make help)
```

## Limitations & next steps

- The `NAIVE` vs. `TILED` comparison requires manually editing `profile_single_inference()` and
  rebuilding — it isn't a single command yet.
- No committed results file. Re-running the profiler for both paths and checking in the CSV output
  (or a small script that runs both and diffs them) would make the tiling win verifiable from the
  repo alone, instead of asserted from memory.
- `computeSIMD` currently just falls back to `computeNaive` — SIMD is a real gap, not an
  implemented-but-unmeasured path.
- No automated test comparing `TILED` output against `NAIVE` output for numerical correctness —
  worth adding before trusting the optimized path for anything beyond profiling.
