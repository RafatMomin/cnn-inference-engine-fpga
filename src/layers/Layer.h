#pragma once

#include <vector>
#include <cstring>
#include <memory>
#include <sstream>
#include <fstream>
#include <cmath>
#include <algorithm>

#include "../Config.h"
#include "../Utils.h"
#include "../Types.h"

namespace ML {

//============================== LayerParams ==============================

class LayerParams {
public:
    LayerParams(const std::size_t elementSize, const std::vector<std::size_t>& dims)
        : LayerParams(elementSize, dims, "") {}
    LayerParams(const std::size_t elementSize, const std::vector<std::size_t>& dims, const Path filePath)
        : elementSize(elementSize), dims(dims), filePath(filePath) {}

    bool isCompatible(const LayerParams& params) const {
        if (elementSize != params.elementSize)
            throw std::runtime_error("Element size mismatch");
        if (dims.size() != params.dims.size())
            throw std::runtime_error("Rank mismatch");
        for (std::size_t i = 0; i < dims.size(); ++i) {
            if (dims[i] != params.dims[i])
                throw std::runtime_error("Dim size mismatch at axis " + std::to_string(i));
        }
        return true;
    }

    inline size_t flat_count() const {
        size_t size = 1;
        for (auto d : dims) size *= d;
        return size;
    }
    inline size_t byte_size() const { return flat_count() * elementSize; }

public:
    const std::size_t elementSize;
    const std::vector<std::size_t> dims;
    const Path filePath;
};

//============================== LayerData ==============================

class LayerData {
public:
    inline LayerData(const LayerParams& params) : params(params) {}
    inline LayerData(const LayerParams& params, const Path path) : params(params.elementSize, params.dims, path) {}

    inline LayerData(const LayerData& other) : params(other.params) {
        allocData();
        std::memcpy(data.get(), other.data.get(), params.byte_size());
    }

    inline bool isAlloced() const { return data != nullptr; }
    inline const LayerParams& getParams() const { return params; }
    inline const void* raw() const { return data.get(); }
    inline void* raw() { return data.get(); }

    template <typename T> void boundsCheck(unsigned int flat_index) const {
        if (sizeof(T) != params.elementSize) {
            std::ostringstream oss;
            oss << "Accessing with wrong element size in `" << params.filePath << "`.";
            throw std::runtime_error(oss.str());
        }
        if (flat_index >= params.flat_count()) {
            std::ostringstream oss;
            oss << "Index " << flat_index << " out of bounds (size " << params.flat_count() << ") in `"
                << params.filePath << "`.";
            throw std::runtime_error(oss.str());
        }
    }

    template <typename T> T& get(unsigned int flat_index) {
#if !defined(NDEBUG)
        boundsCheck<T>(flat_index);
#endif
        return ((T*)data.get())[flat_index];
    }
    template <typename T> T get(unsigned int flat_index) const {
#if !defined(NDEBUG)
        boundsCheck<T>(flat_index);
#endif
        return ((T*)data.get())[flat_index];
    }

    inline void allocData() {
        if (data) return;
        data.reset((char*)(new ui64[(params.byte_size() + 7) / 8])); // 8-byte aligned
    }

    inline void loadData(Path filePath = "");
    inline void saveData(Path filePath = "");

    inline void freeData() { data.reset(); }

    template <typename T> float compare(const LayerData& other) const;                    // L∞ max diff
    template <typename T, typename T_EP=float> bool compareWithin(const LayerData& other,
                                                                  const T_EP epsilon = Config::EPSILON) const;
    template <typename T, typename T_EP=float> bool compareWithinPrint(const LayerData& other,
                                                                       const T_EP epsilon = Config::EPSILON) const;

private:
    LayerParams params;
    std::unique_ptr<char[]> data;
};

//============================== Layer (base) ==============================

class Layer {
public:
    enum class InfType { NAIVE, THREADED, TILED, SIMD };
    enum class LayerType { NONE, CONVOLUTIONAL, DENSE, SOFTMAX, MAX_POOLING };

public:
    Layer(const LayerParams inParams, const LayerParams outParams, LayerType lType)
        : inParams(inParams), outParams(outParams), outData(outParams), lType(lType) {}
    virtual ~Layer() {}

    const LayerParams& getInputParams()  const { return inParams; }
    const LayerParams& getOutputParams() const { return outParams; }
    LayerData& getOutputData()     const { return outData; }
    LayerType getLType()           const { return lType; }
    bool isOutputBufferAlloced()   const { return outData.isAlloced(); }

    bool checkDataInputCompatibility(const LayerData& data) const {
        return inParams.isCompatible(data.getParams());
    }

    virtual void allocLayer() { outData.allocData(); }
    virtual void freeLayer()  { outData.freeData();  }

    virtual void computeNaive(const LayerData& dataIn)   const = 0;
    virtual void computeThreaded(const LayerData& dataIn) const = 0;
    virtual void computeTiled(const LayerData& dataIn)    const = 0;
    virtual void computeSIMD(const LayerData& dataIn)     const = 0;

private:
    LayerParams inParams;
    LayerParams outParams;
    mutable LayerData outData;
    LayerType lType;
};

//============================== LayerData I/O ==============================

inline void LayerData::loadData(Path filePath) {
    if (filePath.empty()) filePath = params.filePath;
    if (filePath.empty()) throw std::runtime_error("No file path given to load data");

    allocData();

#ifdef ZEDBOARD
    FIL file;
    if (f_open(&file, filePath.c_str(), FA_OPEN_EXISTING | FA_READ) != FR_OK)
        throw std::runtime_error("Failed to open binary file: " + filePath);
    UINT bytes_read = 0;
    if ((f_read(&file, data.get(), params.byte_size(), &bytes_read) != FR_OK) || (bytes_read != params.byte_size()))
        throw std::runtime_error("Failed to read file data");
    f_close(&file);
#else
    std::ifstream file(filePath, std::ios::binary);
    if (!file.is_open()) throw std::runtime_error("Failed to open binary file: " + filePath);
    if (!file.read((char*)data.get(), params.byte_size()))
        throw std::runtime_error("Failed to read file data");
#endif
}

inline void LayerData::saveData(Path filePath) {
    if (filePath.empty()) filePath = params.filePath;
    if (filePath.empty()) throw std::runtime_error("No file path given to save data");

    allocData();

#ifdef ZEDBOARD
    FIL file;
    if (f_open(&file, filePath.c_str(), FA_CREATE_ALWAYS | FA_WRITE) != FR_OK)
        throw std::runtime_error("Failed to open binary file for write: " + filePath);
    UINT bytes_written = 0;
    if ((f_write(&file, data.get(), params.byte_size(), &bytes_written) != FR_OK) || (bytes_written != params.byte_size()))
        throw std::runtime_error("Failed to write file data");
    f_close(&file);
#else
    std::ofstream file(filePath, std::ios::binary);
    if (!file.is_open()) throw std::runtime_error("Failed to open binary file for write: " + filePath);
    if (!file.write((const char*)data.get(), params.byte_size()))
        throw std::runtime_error("Failed to write file data");
#endif
}

//============================== LayerData compare ==============================

template <typename T>
float LayerData::compare(const LayerData& other) const {
    const auto& aP = getParams();
    const auto& bP = other.getParams();
    if (aP.elementSize != bP.elementSize) throw std::runtime_error("Element size mismatch in compare");
    if (aP.dims.size() != bP.dims.size()) throw std::runtime_error("Rank mismatch in compare");
    for (size_t i = 0; i < aP.dims.size(); ++i)
        if (aP.dims[i] != bP.dims[i]) throw std::runtime_error("Dim size mismatch in compare");

    const size_t n = aP.flat_count();
    const T* a = reinterpret_cast<const T*>(raw());
    const T* b = reinterpret_cast<const T*>(other.raw());
    float max_diff = 0.f;
    for (size_t i = 0; i < n; ++i) {
        float d = std::fabs(static_cast<float>(a[i] - b[i]));
        if (d > max_diff) max_diff = d;
    }
    return max_diff; // smaller is better
}

template <typename T, typename T_EP>
bool LayerData::compareWithin(const LayerData& other, const T_EP epsilon) const {
    return compare<T>(other) <= static_cast<float>(epsilon);
}

template <typename T, typename T_EP>
bool LayerData::compareWithinPrint(const LayerData& other, const T_EP epsilon) const {
    const float max_diff = compare<T>(other);
    const bool ok = max_diff <= static_cast<float>(epsilon);
    std::ostringstream oss;
    oss << "Comparing outputs (L_inf max error): " << (ok ? "PASS" : "FAIL")
        << " (max_diff=" << max_diff << ", eps=" << epsilon << ")";
    logInfo(oss.str());
    return ok;
}

} // namespace ML
