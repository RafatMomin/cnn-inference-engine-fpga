#pragma once
#include <algorithm>
#include "../Types.h"
#include "../Utils.h"
#include "Layer.h"

namespace ML {

class DenseLayer : public Layer {
public:
    enum class WeightLayout { IN_OUT, OUT_IN }; // [N,M] or [M,N]

    // relu=true for hidden layers, relu=false for final logits
    DenseLayer(const LayerParams inParams, const LayerParams outParams,
               const LayerParams weightParams, const LayerParams biasParams,
               bool relu = true,
               WeightLayout layout = WeightLayout::IN_OUT)
        : Layer(inParams, outParams, LayerType::DENSE),
          weightParam(weightParams), weightData(weightParams),
          biasParam(biasParams),     biasData(biasParams),
          fuse_relu(relu), wlayout(layout) {}

    void allocLayer() override {
        Layer::allocLayer();
        weightData.loadData();
        biasData.loadData();
    }
    void freeLayer() override {
        Layer::freeLayer();
        weightData.freeData();
        biasData.freeData();
    }

    void computeNaive(const LayerData& dataIn) const override {
        const auto& inP  = dataIn.getParams();
        const auto& outP = getOutputData().getParams();

        const std::size_t N  = inP.flat_count();  // flatten H*W*C if needed
        const std::size_t M  = outP.dims[0];      // output units

        // Accept either [N,M] or [M,N] depending on wlayout
        if (biasParam.dims.size() != 1 || biasParam.dims[0] != M)
            throw std::runtime_error("Dense: bias dims mismatch");

        const bool expect_in_out =
            (wlayout == WeightLayout::IN_OUT &&
             weightParam.dims.size() == 2 &&
             weightParam.dims[0] == N && weightParam.dims[1] == M);

        const bool expect_out_in =
            (wlayout == WeightLayout::OUT_IN &&
             weightParam.dims.size() == 2 &&
             weightParam.dims[0] == M && weightParam.dims[1] == N);

        if (!expect_in_out && !expect_out_in)
            throw std::runtime_error("Dense: weight dims/layout mismatch (got [" +
                std::to_string(weightParam.dims[0]) + "," +
                std::to_string(weightParam.dims[1]) + "])");

        auto& out = getOutputData();

        if (wlayout == WeightLayout::IN_OUT) {
            // weights [N, M]
            for (std::size_t j=0; j<M; ++j) {
                float acc = biasData.get<fp32>(j);
                for (std::size_t i=0; i<N; ++i) {
                    const std::size_t w_idx = i * M + j;  // [N,M]
                    acc += dataIn.get<fp32>(i) * weightData.get<fp32>(w_idx);
                }
                out.get<fp32>(j) = fuse_relu ? std::max(0.0f, acc) : acc;
            }
        } else {
            // weights [M, N]  (OUT_IN)
            for (std::size_t j=0; j<M; ++j) {
                float acc = biasData.get<fp32>(j);
                const std::size_t row = j; // output row
                for (std::size_t i=0; i<N; ++i) {
                    const std::size_t w_idx = row * N + i; // [M,N]
                    acc += dataIn.get<fp32>(i) * weightData.get<fp32>(w_idx);
                }
                out.get<fp32>(j) = fuse_relu ? std::max(0.0f, acc) : acc;
            }
        }
    }

    void computeThreaded(const LayerData& dataIn) const override { computeNaive(dataIn); }
    void computeTiled   (const LayerData& dataIn) const override { computeNaive(dataIn); }
    void computeSIMD    (const LayerData& dataIn) const override { computeNaive(dataIn); }

private:
    LayerParams weightParam; LayerData weightData;
    LayerParams biasParam;   LayerData biasData;
    bool fuse_relu;
    WeightLayout wlayout;
};

} // namespace ML
