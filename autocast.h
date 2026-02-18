#pragma once

enum class OpType {
    Linear,
    MatMul,
    QK_T,
    Projection,
    ResidualAdd,
    Softmax,
    LayerNorm,
    Other
};

class Tensor;

namespace amp {

class AutocastContext {
public:
    static void enable(bool on);
    static bool is_enabled();
};

Tensor cast(const Tensor& t, OpType op);

class AutocastGuard {
public:
    AutocastGuard(bool enable);
    ~AutocastGuard();
private:
    bool prev_state;
};

} // namespace amp
