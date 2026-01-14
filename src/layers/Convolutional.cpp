// src/layers/Convolutional.cpp
#include "Convolutional.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

#ifndef ZEDBOARD
#include <thread>
#endif

#include "../Types.h"
#include "../Utils.h"
#include "Layer.h"

namespace ML {

// NHWC + RSCK indexing helpers
static inline std::size_t idx_in(std::size_t h, std::size_t w, std::size_t c,
                                 std::size_t H, std::size_t W, std::size_t C) {
    return ((h * W) + w) * C + c;
}
static inline std::size_t idx_w(std::size_t r, std::size_t s, std::size_t ci, std::size_t co,
                                std::size_t R, std::size_t S, std::size_t Cin, std::size_t Cout) {
    return (((r * S) + s) * Cin + ci) * Cout + co;
}
static inline std::size_t idx_out(std::size_t h, std::size_t w, std::size_t k,
                                  std::size_t Ho, std::size_t Wo, std::size_t K) {
    return ((h * Wo) + w) * K + k;
}

// Derive stride/pad from shapes (uniform stride, symmetric pad).
// For your lab shapes this resolves to stride=1, pad=0, but keeping it generic is harmless.
static inline void infer_stride_pad(std::size_t H, std::size_t W,
                                    std::size_t Ho, std::size_t Wo,
                                    std::size_t R, std::size_t S,
                                    std::size_t& sh, std::size_t& sw,
                                    std::ptrdiff_t& ph, std::ptrdiff_t& pw) {
    sh = (Ho > 1) ? (H >= Ho ? (H - 1) / (Ho - 1) : 1) : 1;
    sw = (Wo > 1) ? (W >= Wo ? (W - 1) / (Wo - 1) : 1) : 1;

    // Solve: Ho = floor((H + 2*ph - R)/sh) + 1  => ph = ((Ho-1)*sh + R - H)/2
    //        Wo = floor((W + 2*pw - S)/sw) + 1
    auto tmp_ph = static_cast<std::ptrdiff_t>(((Ho - 1) * sh + R - H)) / 2;
    auto tmp_pw = static_cast<std::ptrdiff_t>(((Wo - 1) * sw + S - W)) / 2;

    ph = std::max<std::ptrdiff_t>(0, tmp_ph);
    pw = std::max<std::ptrdiff_t>(0, tmp_pw);
}

void ConvolutionalLayer::computeNaive(const LayerData& dataIn) const {
    const auto& inP  = dataIn.getParams();
    const auto& outP = getOutputData().getParams();
    const auto& wP   = weightParam;

    const std::size_t H = inP.dims[0], W = inP.dims[1], Cin = inP.dims[2];
    const std::size_t Ho = outP.dims[0], Wo = outP.dims[1], K = outP.dims[2];
    const std::size_t R = wP.dims[0], S = wP.dims[1], Cin_w = wP.dims[2], Cout = wP.dims[3];
    if (Cin_w != Cin || Cout != K) throw std::runtime_error("Convolution: weight dims mismatch");

    std::size_t sh, sw; std::ptrdiff_t ph, pw;
    infer_stride_pad(H, W, Ho, Wo, R, S, sh, sw, ph, pw);

    auto& out = getOutputData();

    for (std::size_t oh = 0; oh < Ho; ++oh) {
        for (std::size_t ow = 0; ow < Wo; ++ow) {
            const std::ptrdiff_t h0 = static_cast<std::ptrdiff_t>(oh * sh) - ph;
            const std::ptrdiff_t w0 = static_cast<std::ptrdiff_t>(ow * sw) - pw;

            for (std::size_t k = 0; k < K; ++k) {
                float acc = 0.f;

                for (std::size_t r = 0; r < R; ++r) {
                    const std::ptrdiff_t h = h0 + static_cast<std::ptrdiff_t>(r);
                    if (h < 0 || h >= static_cast<std::ptrdiff_t>(H)) continue;

                    for (std::size_t s = 0; s < S; ++s) {
                        const std::ptrdiff_t w = w0 + static_cast<std::ptrdiff_t>(s);
                        if (w < 0 || w >= static_cast<std::ptrdiff_t>(W)) continue;

                        for (std::size_t c = 0; c < Cin; ++c) {
                            acc += dataIn.get<fp32>(idx_in(h, w, c, H, W, Cin))
                                 * weightData.get<fp32>(idx_w(r, s, c, k, R, S, Cin, K));
                        }
                    }
                }
                acc += biasData.get<fp32>(k);
                acc = std::max(0.0f, acc); // fused ReLU
                out.get<fp32>(idx_out(oh, ow, k, Ho, Wo, K)) = acc;
            }
        }
    }
}

void ConvolutionalLayer::computeThreaded(const LayerData& dataIn) const {
#ifdef ZEDBOARD
    // No std::thread on the ZedBoard standalone toolchain; fall back to naive.
    computeNaive(dataIn);
#else
    const auto& inP  = dataIn.getParams();
    const auto& outP = getOutputData().getParams();
    const auto& wP   = weightParam;

    const std::size_t H   = inP.dims[0],  W   = inP.dims[1],  Cin = inP.dims[2];
    const std::size_t Ho  = outP.dims[0], Wo  = outP.dims[1], K   = outP.dims[2];
    const std::size_t R = wP.dims[0], S = wP.dims[1];

    std::size_t sh, sw; std::ptrdiff_t ph, pw;
    infer_stride_pad(H, W, Ho, Wo, R, S, sh, sw, ph, pw);

    auto worker = [&](std::size_t k_begin, std::size_t k_end) {
        for (std::size_t oh = 0; oh < Ho; ++oh) {
            const std::ptrdiff_t h0 = static_cast<std::ptrdiff_t>(oh * sh) - ph;
            for (std::size_t ow = 0; ow < Wo; ++ow) {
                const std::ptrdiff_t w0 = static_cast<std::ptrdiff_t>(ow * sw) - pw;
                for (std::size_t k = k_begin; k < k_end; ++k) {
                    float acc = 0.f;
                    for (std::size_t r = 0; r < R; ++r) {
                        const std::ptrdiff_t h = h0 + static_cast<std::ptrdiff_t>(r);
                        if (h < 0 || h >= static_cast<std::ptrdiff_t>(H)) continue;
                        for (std::size_t s = 0; s < S; ++s) {
                            const std::ptrdiff_t w = w0 + static_cast<std::ptrdiff_t>(s);
                            if (w < 0 || w >= static_cast<std::ptrdiff_t>(W)) continue;
                            for (std::size_t c = 0; c < Cin; ++c) {
                                acc += dataIn.get<fp32>(idx_in(h, w, c, H, W, Cin))
                                     * weightData.get<fp32>(idx_w(r, s, c, k, R, S, Cin, K));
                            }
                        }
                    }
                    acc += biasData.get<fp32>(k);
                    acc = std::max(0.0f, acc);
                    getOutputData().get<fp32>(idx_out(oh, ow, k, Ho, Wo, K)) = acc;
                }
            }
        }
    };

    const std::size_t threads = std::min<std::size_t>(std::thread::hardware_concurrency(), K ? K : 1);
    std::vector<std::thread> pool;
    pool.reserve(threads);

    const std::size_t chunk = (K + threads - 1) / threads;
    for (std::size_t t = 0; t < threads; ++t) {
        const std::size_t k0 = t * chunk;
        const std::size_t k1 = std::min(K, k0 + chunk);
        if (k0 >= k1) break;
        pool.emplace_back(worker, k0, k1);
    }
    for (auto& th : pool) th.join();
#endif
}

void ConvolutionalLayer::computeTiled(const LayerData& dataIn) const {
    const auto& inP  = dataIn.getParams();
    const auto& outP = getOutputData().getParams();
    const auto& wP   = weightParam;

    const std::size_t H=inP.dims[0], W=inP.dims[1], Cin=inP.dims[2];
    const std::size_t Ho=outP.dims[0], Wo=outP.dims[1], K=outP.dims[2];
    const std::size_t R=wP.dims[0], S=wP.dims[1];

    std::size_t sh, sw; std::ptrdiff_t ph, pw;
    infer_stride_pad(H, W, Ho, Wo, R, S, sh, sw, ph, pw);

    const std::size_t Th = 8, Tw = 8;

    for (std::size_t oh0=0; oh0<Ho; oh0+=Th) {
        for (std::size_t ow0=0; ow0<Wo; ow0+=Tw) {
            const std::size_t oh1 = std::min(Ho, oh0 + Th);
            const std::size_t ow1 = std::min(Wo, ow0 + Tw);
            for (std::size_t k=0; k<K; ++k) {
                for (std::size_t oh=oh0; oh<oh1; ++oh) {
                    const std::ptrdiff_t h0 = static_cast<std::ptrdiff_t>(oh * sh) - ph;
                    for (std::size_t ow=ow0; ow<ow1; ++ow) {
                        const std::ptrdiff_t w0 = static_cast<std::ptrdiff_t>(ow * sw) - pw;
                        float acc = 0.f;
                        for (std::size_t r=0; r<R; ++r) {
                            const std::ptrdiff_t h = h0 + static_cast<std::ptrdiff_t>(r);
                            if (h < 0 || h >= static_cast<std::ptrdiff_t>(H)) continue;
                            for (std::size_t s=0; s<S; ++s) {
                                const std::ptrdiff_t w = w0 + static_cast<std::ptrdiff_t>(s);
                                if (w < 0 || w >= static_cast<std::ptrdiff_t>(W)) continue;
                                for (std::size_t c=0; c<Cin; ++c) {
                                    acc += dataIn.get<fp32>(idx_in(h, w, c, H, W, Cin))
                                         * weightData.get<fp32>(idx_w(r, s, c, k, R, S, Cin, K));
                                }
                            }
                        }
                        acc += biasData.get<fp32>(k);
                        acc = std::max(0.0f, acc);
                        getOutputData().get<fp32>(idx_out(oh, ow, k, Ho, Wo, K)) = acc;
                    }
                }
            }
        }
    }
}

void ConvolutionalLayer::computeSIMD(const LayerData& dataIn) const {
    // Baseline fallback; SIMD disabled by default in this lab.
    computeNaive(dataIn);
}

} // namespace ML
