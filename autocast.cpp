#include "autocast.h"
#include "tensor.h"
#include <cmath>

namespace amp {

static thread_local bool autocast_enabled = false;

// ---------------- Context ----------------

void AutocastContext::enable(bool on) {
    autocast_enabled = on;
}

bool AutocastContext::is_enabled() {
    return autocast_enabled;
}

// ---------------- Precision policy ----------------

static bool use_low_precision(OpType op) {
    switch (op) {
        case OpType::Linear:
        case OpType::MatMul:
        case OpType::QK_T:
        case OpType::Projection:
            return true;
        default:
            return false;
    }
}

// ---------------- FP16 simulation ----------------

static inline double fp16_sim(double x) {
    constexpr double scale = 1024.0;
    return std::round(x * scale) / scale;
}

// ---------------- Cast ----------------

Tensor cast(const Tensor& t, OpType op) {
    if (!autocast_enabled || !use_low_precision(op))
        return t;

    if (t.dtype == DType::FP16)
        return t;

    Tensor out = t;
    out.dtype = DType::FP16;

    for (auto& v : out.data) {
        v = fp16_sim(v);
    }

    return out;
}

// ---------------- Guard ----------------

AutocastGuard::AutocastGuard(bool enable) {
    prev_state = autocast_enabled;
    autocast_enabled = enable;
}

AutocastGuard::~AutocastGuard() {
    autocast_enabled = prev_state;
}

} // namespace amp
