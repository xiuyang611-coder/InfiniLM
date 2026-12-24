#pragma once

#include <cstddef>
#include <cstdlib>
#include <vector>

#include "runtime/device.hpp"
#include "runtime/tensor.hpp"

namespace infinilm::models::gemma4_unified {

// Per-thread active decode graph state shared strictly inside the
// gemma4_unified model directory (zero changes to public ForwardContext).
struct ActiveDecodeGraphState {
    bool active{false};
    bool recording_keepalive{false};
    bool slide_use_ring{false};
    size_t slide_kv_cap{0};
    size_t global_kv_cap{0};
    infinilm::runtime::Tensor slide_kv_mask;  // [1, slide_kv_cap] when !slide_use_ring
    infinilm::runtime::Tensor global_kv_mask; // [1, global_kv_cap]
    std::vector<infinilm::runtime::Tensor> ring_kv;
    std::vector<infinilm::runtime::Tensor> keepalive;
};

inline ActiveDecodeGraphState *&current_decode_graph() {
    thread_local ActiveDecodeGraphState *ptr = nullptr;
    return ptr;
}

inline void keep_for_graph(const infinilm::runtime::Tensor &t) {
    if (auto *gs = current_decode_graph(); gs != nullptr && gs->recording_keepalive && t) {
        gs->keepalive.push_back(t);
    }
}

inline bool decode_graph_disabled_by_env() {
    static const bool disabled = [] {
        const char *v = std::getenv("GEMMA4_DISABLE_DECODE_GRAPH");
        return v != nullptr && v[0] == '1';
    }();
    return disabled;
}

inline bool decode_graph_device_supported(infinilm::runtime::Device::Type dev) {
    return dev == infinilm::runtime::Device::Type::kMars
        || dev == infinilm::runtime::Device::Type::kMetax
        || dev == infinilm::runtime::Device::Type::kNvidia;
}

// Per-thread active prefill cache shared strictly inside the gemma4_unified
// model directory (zero changes to public ForwardContext). Reuses additive
// attention masks across all 48 layers of a single prefill forward.
struct ActivePrefillState {
    infinilm::runtime::Tensor slide_mask;
    infinilm::runtime::Tensor global_mask;
    size_t slide_mask_seq{0};
    size_t slide_mask_total{0};
    size_t slide_mask_past{0};
    size_t global_mask_seq{0};
    size_t global_mask_total{0};
};

inline ActivePrefillState *&current_prefill_state() {
    thread_local ActivePrefillState *ptr = nullptr;
    return ptr;
}

} // namespace infinilm::models::gemma4_unified
