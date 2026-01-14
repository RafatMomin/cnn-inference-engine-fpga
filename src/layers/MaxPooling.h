#pragma once
#include <limits>
#include "../Types.h"
#include "../Utils.h"
#include "Layer.h"

namespace ML {

class MaxPooling2D : public Layer {
public:
    MaxPooling2D(const LayerParams inParams, const LayerParams outParams,
                 std::size_t pool_h = 2, std::size_t pool_w = 2)
        : Layer(inParams, outParams, LayerType::MAX_POOLING),
          PH(pool_h), PW(pool_w) {}

    void computeNaive(const LayerData& dataIn) const override {
        const auto& inP  = dataIn.getParams();
        const auto& outP = getOutputData().getParams();

        const std::size_t H = inP.dims[0], W = inP.dims[1], C = inP.dims[2];
        const std::size_t Ho = outP.dims[0], Wo = outP.dims[1];

        // assume no padding, stride inferred
        const std::size_t sh = (Ho ? H / Ho : PH);
        const std::size_t sw = (Wo ? W / Wo : PW);

        auto& out = getOutputData();
        for (std::size_t oh=0; oh<Ho; ++oh) {
            for (std::size_t ow=0; ow<Wo; ++ow) {
                const std::size_t h0 = oh * sh;
                const std::size_t w0 = ow * sw;
                for (std::size_t c=0; c<C; ++c) {
                    float m = -std::numeric_limits<float>::infinity();
                    for (std::size_t r=0; r<PH; ++r) {
                        const std::size_t h = h0 + r; if (h >= H) break;
                        for (std::size_t s=0; s<PW; ++s) {
                            const std::size_t w = w0 + s; if (w >= W) break;
                            const std::size_t i = ((h * W) + w) * C + c;
                            m = std::max(m, dataIn.get<fp32>(i));
                        }
                    }
                    const std::size_t o = ((oh * Wo) + ow) * C + c;
                    out.get<fp32>(o) = m;
                }
            }
        }
    }

    void computeThreaded(const LayerData& dataIn) const override { computeNaive(dataIn); }
    void computeTiled   (const LayerData& dataIn) const override { computeNaive(dataIn); }
    void computeSIMD    (const LayerData& dataIn) const override { computeNaive(dataIn); }

private:
    std::size_t PH, PW;
};

} // namespace ML
