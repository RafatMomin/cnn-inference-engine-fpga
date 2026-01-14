# CNN Inference Engine (C++ / FPGA)

A high-performance C++ convolutional neural network (CNN) inference engine built from scratch, validated against TensorFlow, profiled at the layer level, and deployed on both x86 CPUs and a Xilinx Zynq FPGA (ZedBoard).

This project demonstrates low-level ML systems design, embedded performance profiling, and cross-platform deployment for edge inference.

---

## 🚀 Features

- End-to-end CNN inference in **pure C++**
- Supports:
  - Convolution (NHWC)
  - Max Pooling
  - Dense (Fully Connected) layers
  - ReLU and Softmax
- **Layer-wise accuracy validation** against TensorFlow golden outputs
- **Per-layer runtime profiling**
  - `std::chrono` on x86
  - `XTime_GetTime` on ZedBoard (no OS dependencies)
- Cross-platform execution:
  - x86 Linux
  - ARM Cortex-A9 (Zynq-7000 / ZedBoard)
- Clean separation of model, layers, and runtime

---

## 🧠 Model

- TinyImageNet-style CNN
- Input: `64×64×3`
- Output: 200-class logits
- All weights and activations loaded from binary files
- Matches TensorFlow inference numerically within tolerance

---

## 📊 Profiling

Each layer is timed independently during a single inference pass.

Example output:
Layer Time (ms) Fraction
L0 12.4 18.7%
L1 15.1 22.8%
L2 2.3 3.5%

Results are also emitted in CSV format for plotting and analysis.

---

## 🛠 Build (x86)

```bash
make clean
make build
./build/ml
⚙️ Build & Run (ZedBoard / Zynq)
1. Upload model data to SD card
./scripts/file_transfer_vitis
./scripts/upload_data
2. Create Vitis workspace
./scripts/create_vitis -xsa_path scripts/test_hardware.xsa
3. Build and flash
./scripts/flash_vitis
📐 Accuracy Validation

Every layer output is compared against TensorFlow golden binaries

L∞ error reported per layer

Ensures numerical correctness before performance tuning

🔍 Why This Project Matters

This project focuses on how ML actually runs on hardware, not just training models.

It demonstrates:

Systems-level ML understanding

Performance profiling without heavyweight frameworks

Embedded/FPGA deployment skills

Clean, maintainable C++ design

📌 Tech Stack

C++ (C++11 / C++17)

GNU toolchain (x86, ARM)

Xilinx Vitis

Zynq-7000 (ZedBoard)

TensorFlow (golden reference only)

📎 Notes

This project was developed independently as a systems-level ML runtime and is suitable for extension into:

Quantized inference

SIMD acceleration

FPGA hardware offload

Multi-threaded CPU optimization
