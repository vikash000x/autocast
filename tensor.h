// tensor.h
#pragma once

#include <vector>
#include <cassert>
#include <cstring>
#include <cmath>
#include <algorithm>

enum class DType {
    FP32,
    FP16
};

// --- Optimized Tensor Classes ---
class Tensor {
public:
    std::vector<double> data;
    std::vector<size_t> shape;
     DType dtype = DType::FP32; 

    size_t size() const { return data.size(); }
    size_t ndim() const { return shape.size(); }

    size_t dim(size_t i) const {
        if (i >= shape.size()) {
            return 1; // for broadcasting
        }
        return shape[i];
    }

    Tensor() : data(), shape() {}

    explicit Tensor(const std::vector<size_t>& s) : shape(s) {
        size_t total_size = 1;
        for (size_t d : shape) total_size *= d;
        data.resize(total_size, 0.0);
    }

    Tensor(const std::vector<size_t>& s, double val) : shape(s) {
        size_t total_size = 1;
        for (size_t d : shape) total_size *= d;
        data.resize(total_size, val);
    }

    double& operator[](size_t idx) { return data[idx]; }
    const double& operator[](size_t idx) const { return data[idx]; }

    size_t index(const std::vector<size_t>& indices) const {
        assert(indices.size() == shape.size());
        size_t idx = 0;
        size_t multiplier = 1;
        for (int i = (int)shape.size() - 1; i >= 0; --i) {
            idx += indices[i] * multiplier;
            multiplier *= shape[i];
        }
        return idx;
    }

    double& at(const std::vector<size_t>& indices) {
        return data[index(indices)];
    }

    const double& at(const std::vector<size_t>& indices) const {
        return data[index(indices)];
    }

    void fill(double val) {
        std::fill(data.begin(), data.end(), val);
    }

    void zero() {
        if (!data.empty()) {
            std::memset(data.data(), 0, data.size() * sizeof(double));
        }
    }

    bool has_nan() const {
        for (double v : data) {
            if (std::isnan(v)) return true;
        }
        return false;
    }

    Tensor& operator=(const Tensor& other) {
        if (this != &other) {
            shape = other.shape;
            data = other.data;
        }
        return *this;
    }
};
