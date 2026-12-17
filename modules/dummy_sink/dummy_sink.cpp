#include "core_sdk_abi.h"

#include <yaml-cpp/yaml.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <string>

namespace {

uint64_t now_ns() {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch())
            .count());
}

struct DummySinkImpl {
    CoreModule vtable{};
    bool simulate_estop = false;
    uint64_t estop_after_packets = 0;
    bool verify_payload = true;

    std::atomic<CoreModuleState> state{CORE_STATE_LOADED};
    std::atomic<CoreStatus> last_error{CORE_OK};
    std::atomic<uint64_t> last_heartbeat_ns{0};
    std::atomic<uint64_t> received_count{0};
    std::atomic<uint64_t> error_count{0};
};

DummySinkImpl* as_impl(CoreModule* self) {
    return self ? static_cast<DummySinkImpl*>(self->impl) : nullptr;
}

CoreStatus sink_get_info(CoreModule* self, CoreModuleInfo* out_info) {
    if (!self || !out_info) {
        return CORE_ERR_INVALID_ARG;
    }
    out_info->abi_major = CORE_SDK_ABI_MAJOR;
    out_info->abi_minor = CORE_SDK_ABI_MINOR;
    out_info->name = "dummy_sink";
    out_info->version = "0.1.0";
    out_info->git_hash = "protoa-dev";
    return CORE_OK;
}

CoreStatus sink_init(CoreModule* self, const char* config_path) {
    auto* impl = as_impl(self);
    if (!impl) {
        return CORE_ERR_INVALID_ARG;
    }

    if (config_path && config_path[0] != '\0') {
        try {
            YAML::Node cfg = YAML::LoadFile(config_path);
            if (cfg["simulate_estop"]) {
                impl->simulate_estop = cfg["simulate_estop"].as<bool>();
            }
            if (cfg["estop_after_packets"]) {
                impl->estop_after_packets = cfg["estop_after_packets"].as<uint64_t>();
            }
            if (cfg["verify_payload"]) {
                impl->verify_payload = cfg["verify_payload"].as<bool>();
            }
        } catch (const YAML::Exception&) {
            return CORE_ERR_CONFIG;
        }
    }

    impl->last_heartbeat_ns.store(now_ns());
    impl->state.store(CORE_STATE_INITIALIZED);
    return CORE_OK;
}

CoreStatus sink_set_output_cb(CoreModule* /*self*/, CoreOutputCallback /*cb*/, void* /*bus_ctx*/) {
    return CORE_OK;
}

CoreStatus sink_start(CoreModule* self) {
    auto* impl = as_impl(self);
    if (!impl) {
        return CORE_ERR_INVALID_ARG;
    }
    impl->last_heartbeat_ns.store(now_ns());
    impl->state.store(CORE_STATE_RUNNING);
    return CORE_OK;
}

CoreStatus sink_push_input(CoreModule* self, const CorePacket* packet) {
    auto* impl = as_impl(self);
    if (!impl || !packet) {
        return CORE_ERR_INVALID_ARG;
    }

    if (impl->verify_payload) {
        if (!packet->data_ptr || packet->data_size == 0) {
            impl->error_count.fetch_add(1);
            impl->last_error.store(CORE_ERR_INVALID_ARG);
            return CORE_ERR_INVALID_ARG;
        }
        const auto* bytes = static_cast<const uint8_t*>(packet->data_ptr);
        uint8_t expected = static_cast<uint8_t>(packet->packet_id & 0xFF);
        if (bytes[0] != expected) {
            impl->error_count.fetch_add(1);
            impl->last_error.store(CORE_ERR_FAULT);
            return CORE_ERR_FAULT;
        }
    }

    uint64_t count = impl->received_count.fetch_add(1) + 1;
    impl->last_heartbeat_ns.store(now_ns());

    if (impl->simulate_estop && count >= impl->estop_after_packets) {
        impl->error_count.fetch_add(1);
        impl->last_error.store(CORE_ERR_FATAL_ESTOP);
        impl->state.store(CORE_STATE_ESTOP);
        return CORE_ERR_FATAL_ESTOP;
    }

    return CORE_OK;
}

CoreStatus sink_get_health(CoreModule* self, CoreHealth* out_health) {
    auto* impl = as_impl(self);
    if (!impl || !out_health) {
        return CORE_ERR_INVALID_ARG;
    }
    std::memset(out_health, 0, sizeof(CoreHealth));
    out_health->state = impl->state.load();
    out_health->last_heartbeat_ns = impl->last_heartbeat_ns.load();
    out_health->avg_takt_ms = 1.0;
    out_health->error_count = impl->error_count.load();
    out_health->last_error = impl->last_error.load();

    if (out_health->last_error == CORE_ERR_FATAL_ESTOP || out_health->state == CORE_STATE_ESTOP) {
        std::snprintf(out_health->last_error_msg, sizeof(out_health->last_error_msg),
                      "Simulated E-Stop triggered after %llu packets",
                      static_cast<unsigned long long>(impl->received_count.load()));
        return CORE_ERR_FATAL_ESTOP;
    }
    return CORE_OK;
}

CoreStatus sink_stop(CoreModule* self) {
    auto* impl = as_impl(self);
    if (!impl) {
        return CORE_ERR_INVALID_ARG;
    }
    if (impl->state.load() != CORE_STATE_ESTOP) {
        impl->state.store(CORE_STATE_STOPPED);
    }
    return CORE_OK;
}

void sink_destroy(CoreModule* self) {
    auto* impl = as_impl(self);
    delete impl;
}

} // namespace

extern "C" CORE_SDK_EXPORT CoreStatus core_create_module(CoreModule** out_module) {
    if (!out_module) {
        return CORE_ERR_INVALID_ARG;
    }
    auto* impl = new DummySinkImpl();
    impl->vtable.get_info = &sink_get_info;
    impl->vtable.init = &sink_init;
    impl->vtable.set_output_cb = &sink_set_output_cb;
    impl->vtable.start = &sink_start;
    impl->vtable.push_input = &sink_push_input;
    impl->vtable.get_health = &sink_get_health;
    impl->vtable.stop = &sink_stop;
    impl->vtable.destroy = &sink_destroy;
    impl->vtable.impl = impl;

    *out_module = &impl->vtable;
    return CORE_OK;
}
