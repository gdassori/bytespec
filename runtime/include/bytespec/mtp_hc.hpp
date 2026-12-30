#pragma once

#include "bytespec/hc.hpp"

namespace bytespec {

// Own the small decoded FP32 norm. Matrix bytes remain in the model mapping.
// Rebuild the view on demand so copies never alias a different object's norm.
struct MtpHcProjection {
    std::vector<float> norm;
    HcMatrix down, up;

    HcWeights view() const & { return {norm, down, up}; }
    HcWeights view() const && = delete;
};

struct MtpHcBindings {
    MtpHcProjection attention, ffn, head;
};

// Config must come from this Qwen4 model. Keep the model alive for the lifetime
// of the bindings, and keep each binding alive while using its HcWeights view.
MtpHcBindings bind_mtp_hc(const ModelFile& model, const Qwen4Config& config);
MtpHcBindings bind_mtp_hc(const ModelFile&&, const Qwen4Config&) = delete;

} // namespace bytespec
