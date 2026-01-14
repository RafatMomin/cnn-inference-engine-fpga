// src/ML.cpp
#include <iostream>
#include <sstream>
#include <vector>
#include <cstring>
#include <algorithm>
#include <cmath>
#include <chrono>

#include "Config.h"
#include "Model.h"
#include "Types.h"
#include "Utils.h"
#include "layers/Convolutional.h"
#include "layers/Dense.h"
#include "layers/Layer.h"
#include "layers/MaxPooling.h"
#ifdef ZEDBOARD
#include "Utils.h"   // has Timer
#else
#include <chrono>
#endif



#ifdef ZEDBOARD
extern "C" {
#include "xtime_l.h"   // XTime_GetTime, COUNTS_PER_SECOND
}
#else
#include <chrono>
#endif


// #include "layers/Softmax.h"  // not needed; we softmax only for compare

namespace ML {

// ----------------- Helpers -----------------

static inline LayerParams LPfp32(const std::vector<std::size_t>& dims,
                                 const Path& file = Path("")) {
    return LayerParams(sizeof(fp32), dims, file);
}

// Load a golden tensor and compare
static bool compareLayerOutput(const LayerData& got,
                               const std::vector<std::size_t>& dims,
                               const Path& goldenFile) {
    LayerData golden(LPfp32(dims, goldenFile));
    std::cout << "Opening golden: " << goldenFile.c_str() << "\n";
    golden.loadData(goldenFile);
    return got.compareWithinPrint<fp32>(golden, Config::EPSILON);
}

// Numerically-stable softmax into a fresh LayerData (for comparisons only)
static LayerData softmaxTemp(const LayerData& logits) {
    const auto& p = logits.getParams();           // expect {200}
    LayerData probs(LayerParams(sizeof(fp32), p.dims));
    probs.allocData();

    // find max for stability
    float maxv = -1e30f;
    for (std::size_t i = 0; i < p.flat_count(); ++i)
        maxv = std::max(maxv, logits.get<fp32>(i));

    // exponentiate and sum
    double sum = 0.0;
    for (std::size_t i = 0; i < p.flat_count(); ++i) {
        double e = std::exp(static_cast<double>(logits.get<fp32>(i) - maxv));
        probs.get<fp32>(i) = static_cast<float>(e);
        sum += e;
    }
    // normalize
    const float inv_sum = static_cast<float>(1.0 / sum);
    for (std::size_t i = 0; i < p.flat_count(); ++i)
        probs.get<fp32>(i) *= inv_sum;

    return probs;
}

// Build the CNN model (weights in data/model/*)
static Model buildToyModel(const std::string& modelDirStr) {
    Model m;

    // L0: Conv(5x5, 3→32) : 64x64x3 -> 60x60x32
    m.addLayer<ConvolutionalLayer>(
        LPfp32({64, 64,  3}),
        LPfp32({60, 60, 32}),
        LPfp32({5, 5, 3, 32},  Path(std::string(modelDirStr + "/conv1_weights.bin"))),
        LPfp32({32},            Path(std::string(modelDirStr + "/conv1_biases.bin")))
    );

    // L1: Conv(5x5, 32→32) : 60x60x32 -> 56x56x32
    m.addLayer<ConvolutionalLayer>(
        LPfp32({60, 60, 32}),
        LPfp32({56, 56, 32}),
        LPfp32({5, 5, 32, 32}, Path(std::string(modelDirStr + "/conv2_weights.bin"))),
        LPfp32({32},           Path(std::string(modelDirStr + "/conv2_biases.bin")))
    );

    // L2: MaxPool(2x2, s=2) : 56x56x32 -> 28x28x32
    m.addLayer<MaxPooling2D>(
        LPfp32({56, 56, 32}),
        LPfp32({28, 28, 32}),
        2, 2
    );

    // L3: Conv(3x3, 32→64) : 28x28x32 -> 26x26x64
    m.addLayer<ConvolutionalLayer>(
        LPfp32({28, 28, 32}),
        LPfp32({26, 26, 64}),
        LPfp32({3, 3, 32, 64}, Path(std::string(modelDirStr + "/conv3_weights.bin"))),
        LPfp32({64},           Path(std::string(modelDirStr + "/conv3_biases.bin")))
    );

    // L4: Conv(3x3, 64→64) : 26x26x64 -> 24x24x64
    m.addLayer<ConvolutionalLayer>(
        LPfp32({26, 26, 64}),
        LPfp32({24, 24, 64}),
        LPfp32({3, 3, 64, 64}, Path(std::string(modelDirStr + "/conv4_weights.bin"))),
        LPfp32({64},           Path(std::string(modelDirStr + "/conv4_biases.bin")))
    );

    // L5: MaxPool(2x2, s=2) : 24x24x64 -> 12x12x64
    m.addLayer<MaxPooling2D>(
        LPfp32({24, 24, 64}),
        LPfp32({12, 12, 64}),
        2, 2
    );

    // L6: Conv(3x3, 64→64) : 12x12x64 -> 10x10x64
    m.addLayer<ConvolutionalLayer>(
        LPfp32({12, 12, 64}),
        LPfp32({10, 10, 64}),
        LPfp32({3, 3, 64, 64}, Path(std::string(modelDirStr + "/conv5_weights.bin"))),
        LPfp32({64},           Path(std::string(modelDirStr + "/conv5_biases.bin")))
    );

    // L7: Conv(3x3, 64→128) : 10x10x64 -> 8x8x128
    m.addLayer<ConvolutionalLayer>(
        LPfp32({10, 10, 64}),
        LPfp32({ 8,  8,128}),
        LPfp32({3, 3, 64,128}, Path(std::string(modelDirStr + "/conv6_weights.bin"))),
        LPfp32({128},          Path(std::string(modelDirStr + "/conv6_biases.bin")))
    );

    // L8: MaxPool(2x2, s=2) : 8x8x128 -> 4x4x128
    m.addLayer<MaxPooling2D>(
        LPfp32({8, 8,128}),
        LPfp32({4, 4,128}),
        2, 2
    );

    // L9: Dense(2048→256) with ReLU
    m.addLayer<DenseLayer>(
        LPfp32({4, 4,128}),
        LPfp32({256}),
        LPfp32({2048, 256}, Path(std::string(modelDirStr + "/dense1_weights.bin"))),
        LPfp32({256},       Path(std::string(modelDirStr + "/dense1_biases.bin"))),
        /*relu=*/true
    );

    // L10: Dense(256→200) linear (logits), weights stored [N,M] = [256,200]
    m.addLayer<DenseLayer>(
        LPfp32({256}),
        LPfp32({200}),
        LPfp32({256, 200}, Path(std::string(modelDirStr + "/dense2_weights.bin"))),
        LPfp32({200},      Path(std::string(modelDirStr + "/dense2_biases.bin"))),
        /*relu=*/false
    );

    m.allocLayers();
    return m;
}

// ----------------- Test runners -----------------

void runBasicTest() {
    logInfo("--- runBasicTest ---");
    // Tiny IO sanity check
    std::string imgPath = "data/image_0.bin";
    LayerData a(LPfp32({4}));
    std::cout << "Opened binary file " << imgPath << "\n";
    a.loadData(Path(std::move(imgPath))); // reads the file; we’ll print 4 vals

    LayerData y(LPfp32({4}));
    y.allocData();
    for (std::size_t i = 0; i < 4; ++i) {
        float v = a.get<fp32>(i) - 0.1f;
        y.get<fp32>(i) = v > 0.f ? v : 0.f;
    }

    std::ostringstream oss;
    oss << "First 4 values after toy ReLU: ";
    for (std::size_t i = 0; i < 4; ++i)
        oss << y.get<fp32>(i) << (i + 1 < 4 ? ", " : "");
    logInfo(oss.str());
}

void runLayerTest() {
    logInfo("--- runLayerTest ---");

    const std::string dataDir  = "data";
    const std::string modelDir = "data/model";

    Model model = buildToyModel(modelDir);
    const Layer::InfType type = Layer::InfType::NAIVE;

    auto goldPathStr = [&](int img, int layer_idx) {
        return dataDir + "/image_" + std::to_string(img) + "_data/layer_" +
               std::to_string(layer_idx) + "_output.bin";
    };

    const int NUM_IMAGES = 3;
    for (int img = 0; img < NUM_IMAGES; ++img) {
        std::cout << "\n===== Per-Layer Compare: Image " << img << " =====\n";

        // Input
        std::string imgPath = dataDir + "/image_" + std::to_string(img) + ".bin";
        std::cout << "Loading input: " << imgPath << "\n";
        LayerData in(LPfp32({64,64,3}));
        in.loadData(Path(std::move(imgPath)));

        const std::vector<std::vector<std::size_t>> outShapes = {
            {60,60,32}, {56,56,32}, {28,28,32},
            {26,26,64}, {24,24,64}, {12,12,64},
            {10,10,64}, { 8, 8,128}, {4,4,128}
        };

        const LayerData* curr = &in;

        // Layers 0..8 (feature maps)
        for (int li = 0; li <= 8; ++li) {
            const LayerData& out = model(*curr, li, type);
            std::string gpath = goldPathStr(img, li);
            std::cout << "Comparing layer " << li << " against: " << gpath << "\n";
            bool ok = compareLayerOutput(out, outShapes[li], Path(std::move(gpath)));
            if (!ok) logError("Layer " + std::to_string(li) + " mismatch.");
            curr = &out;
        }

        // Layer 9: Flatten (gold provided separately)
        {
            LayerData flat(LPfp32({2048}));
            flat.allocData();
            std::memcpy(flat.raw(), curr->raw(), flat.getParams().byte_size());
            std::string gpath = goldPathStr(img, 9);
            std::cout << "Comparing Flatten (9) against: " << gpath << "\n";
            bool ok = compareLayerOutput(flat, {2048}, Path(std::move(gpath)));
            if (!ok) logError("Flatten (layer_9) mismatch.");
        }

        // L10: Dense(2048->256)
        {
            const LayerData& out10 = model(*curr, 9, type);
            std::string gpath = goldPathStr(img, 10);
            std::cout << "Comparing layer 10 against: " << gpath << "\n";
            bool ok = compareLayerOutput(out10, {256}, Path(std::move(gpath)));
            if (!ok) logError("Layer 10 mismatch.");
            curr = &out10;
        }

        // L11: Dense(256->200) -> Softmax compare
        {
            const LayerData& logits11 = model(*curr, 10, type);
            std::string gpath = goldPathStr(img, 11);
            std::cout << "Comparing layer 11 (with softmax) against: " << gpath << "\n";
            LayerData probs11 = softmaxTemp(logits11);
            bool ok = compareLayerOutput(probs11, {200}, Path(std::move(gpath)));
            if (!ok) logError("Layer 11 mismatch.");
        }
    }
}

void runModelTest() {
    logInfo("--- runModelTest ---");

    const std::string dataDir  = "data";
    const std::string modelDir = "data/model";

    Model model = buildToyModel(modelDir);
    const Layer::InfType type = Layer::InfType::NAIVE;

    const int NUM_IMAGES = 3;
    for (int img = 0; img < NUM_IMAGES; ++img) {
        std::cout << "\n===== End-to-End Compare: Image " << img << " =====\n";

        std::string imgPath = dataDir + "/image_" + std::to_string(img) + ".bin";
        std::cout << "Loading input (E2E): " << imgPath << "\n";
        LayerData in(LPfp32({64,64,3}));
        in.loadData(Path(std::move(imgPath)));

        const LayerData* curr = &in;
        for (int li = 0; li <= 10; ++li) {
            curr = &model(*curr, li, type);
        }

        std::string gpath = dataDir + "/image_" + std::to_string(img) + "_data/layer_11_output.bin";
        std::cout << "Comparing E2E (with softmax) against: " << gpath << "\n";
        LayerData probsE2E = softmaxTemp(*curr);
        bool ok = compareLayerOutput(probsE2E, {200}, Path(std::move(gpath)));
        if (!ok) logError("Final logits mismatch (image " + std::to_string(img) + ").");
    }
}

// ----------------- Profiling (x86 & ZedBoard) -----------------


// Time a single pass and capture per-layer times.
// Returns total ms and fills layer_ms[0..10].
// --- Cross-platform timing helpers ---

// ===================== Profiling (Zed vs PC) =====================
#ifdef ZEDBOARD
// ---- ZedBoard branch: use XTime_GetTime ----
static double profile_single_inference(std::vector<double>& layer_ms) {
    const std::string dataDir  = "data";
    const std::string modelDir = "data/model";

    Model model = buildToyModel(modelDir);
    const Layer::InfType type = Layer::InfType::NAIVE;

    // Input (use image_0.bin for consistency)
    std::string imgPath = dataDir + "/image_0.bin";
    LayerData in(LPfp32({64,64,3}));
    in.loadData(Path(std::move(imgPath)));

    // Warm-up
    const LayerData* curr = &in;
    for (int li = 0; li <= 10; ++li) curr = &model(*curr, li, type);

    // Measured pass
    layer_ms.assign(11, 0.0);
    curr = &in;

    XTime t0_total, t1_total;
    XTime_GetTime(&t0_total);

    for (int li = 0; li <= 10; ++li) {
        XTime t0, t1;
        XTime_GetTime(&t0);
        const LayerData& out = model(*curr, li, type);
        XTime_GetTime(&t1);

        double ms = 1000.0 * static_cast<double>(t1 - t0) / static_cast<double>(COUNTS_PER_SECOND);
        layer_ms[li] = ms;
        curr = &out;
    }

    XTime_GetTime(&t1_total);
    double total_ms = 1000.0 * static_cast<double>(t1_total - t0_total) / static_cast<double>(COUNTS_PER_SECOND);
    return total_ms;
}

#else
// ---- PC branch: use std::chrono ----
using Clock = std::chrono::steady_clock;
using Ms    = std::chrono::duration<double, std::milli>;

static double profile_single_inference(std::vector<double>& layer_ms) {
    const std::string dataDir  = "data";
    const std::string modelDir = "data/model";

    Model model = buildToyModel(modelDir);
    const Layer::InfType type = Layer::InfType::NAIVE;

    // Input (use image_0.bin for consistency)
    std::string imgPath = dataDir + "/image_0.bin";
    LayerData in(LPfp32({64,64,3}));
    in.loadData(Path(std::move(imgPath)));

    // Warm-up
    const LayerData* curr = &in;
    for (int li = 0; li <= 10; ++li) curr = &model(*curr, li, type);

    // Measured pass
    layer_ms.assign(11, 0.0);
    curr = &in;

    const auto t0_total = Clock::now();
    for (int li = 0; li <= 10; ++li) {
        const auto t0 = Clock::now();
        const LayerData& out = model(*curr, li, type);
        const auto t1 = Clock::now();
        layer_ms[li] = std::chrono::duration_cast<Ms>(t1 - t0).count();
        curr = &out;
    }
    const auto t1_total = Clock::now();
    return std::chrono::duration_cast<Ms>(t1_total - t0_total).count();
}
#endif

static void runProfiling() {
    std::vector<double> layer_ms;
    double total_ms = profile_single_inference(layer_ms);

    double sum_layers = 0.0;
    for (double v : layer_ms) sum_layers += v;

    std::cout << "\n=== Profiling (single inference) ===\n";
    std::cout << "Total wall (ms): " << total_ms << "\n";
    std::cout << "Layer  ms      fraction\n";
    for (int li = 0; li <= 10; ++li) {
        double frac = (sum_layers > 0.0) ? (layer_ms[li] / sum_layers) : 0.0;
        std::cout << "L" << li << "     "
                  << layer_ms[li] << "     "
                  << (frac * 100.0) << "%\n";
    }

    // CSV block (easy to scrape)
    std::cout << "CSV_LAYER_FRACTIONS\n";
    std::cout << "layer,ms,fraction\n";
    for (int li = 0; li <= 10; ++li) {
        double frac = (sum_layers > 0.0) ? (layer_ms[li] / sum_layers) : 0.0;
        std::cout << li << "," << layer_ms[li] << "," << frac << "\n";
    }
    std::cout << "CSV_END\n";
}




void runTests() {
    logInfo("=== CprE 487/587 ML Framework Tests ===");
    runBasicTest();
    runLayerTest();
    runModelTest();
    logInfo("=== All tests completed ===");
}

}
// namespace ML

// ----------------- main() -----------------

#ifdef ZEDBOARD
#include <file_transfer/file_transfer.h>
extern "C" {
#include "xil_printf.h"
#include "ff.h"
}
int main() {
    try {
        FATFS fatfs;
        if (f_mount(&fatfs, "/", 1) != FR_OK) {
            throw std::runtime_error("Failed to mount SD card. Is it plugged in?");
        }
        ML::runTests();
        ML::runProfiling();
    } catch (const std::exception& e) {
        std::cerr << "\n\n----- EXCEPTION THROWN -----\n" << e.what() << '\n';
    }
    std::cout << "\n\n----- STARTING FILE TRANSFER SERVER -----\n";
    FileServer::start_file_transfer_server();
}
#else
int main() {
    ML::runTests();
    ML:: runProfiling();
   
    return 0;
}
#endif