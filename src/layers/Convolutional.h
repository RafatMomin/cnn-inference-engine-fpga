#pragma once
#include "../Types.h"
#include "../Utils.h"
#include "Layer.h"

namespace ML {

class ConvolutionalLayer : public Layer {
public:
    ConvolutionalLayer(const LayerParams inParams, const LayerParams outParams,
                       const LayerParams weightParams, const LayerParams biasParams)
        : Layer(inParams, outParams, LayerType::CONVOLUTIONAL),
          weightParam(weightParams), weightData(weightParams),
          biasParam(biasParams),     biasData(biasParams) {}

    const LayerParams& getWeightParams() const { return weightParam; }
    const LayerParams& getBiasParams()   const { return biasParam;   }
    const LayerData&   getWeightData()   const { return weightData;  }
    const LayerData&   getBiasData()     const { return biasData;    }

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

    void computeNaive   (const LayerData& dataIn) const override;
    void computeThreaded(const LayerData& dataIn) const override;
    void computeTiled   (const LayerData& dataIn) const override;
    void computeSIMD    (const LayerData& dataIn) const override;

private:
    LayerParams weightParam; LayerData weightData;
    LayerParams biasParam;   LayerData biasData;
};

} // namespace ML
