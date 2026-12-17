#include "core_sdk_abi.h"

#include <yaml-cpp/yaml.h>

#include <atomic>
#include <chrono>
#include <cstring>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace {

uint64_t now_ns() {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch())
            .count());
}

struct OwnedPacketData {
    std::string type;
    std::string meta_json;
    std::vector<uint8_t> payload;
};

void release_owned_packet(void* owner_ctx, const CorePacket* /*packet*/) {
    auto* owned = static_cast<OwnedPacketData*>(owner_ctx);
    delete owned;
}

struct DummySourceImpl {
    CoreModule vtable{};
    uint32_t interval_ms = 15;
    uint64_t max_packets = 10;
    size_t payload_size = 64;
    std::string packet_type = "telemetry";

    CoreOutputCallback output_cb = nullptr;
    void* bus_ctx = nullptr;

    std::atomic<CoreModuleState> state{CORE_STATE_LOADED};
    std::atomic<uint64_t> last_heartbeat_ns{0};
    std::atomic<uint64_t> error_count{0};
    std::atomic<bool> stop_flag{false};
    std::thread worker;
};

DummySourceImpl* as_impl(CoreModule* self) {
    return self ? static_cast<DummySourceImpl*>(self->impl) : nullptr;
}

CoreStatus src_get_info(CoreModule* self, CoreModuleInfo* out_info) {
    if (!self || !out_info) {
        return CORE_ERR_INVALID_ARG;
    }
    out_info->abi_major = CORE_SDK_ABI_MAJOR;
    out_info->abi_minor = CORE_SDK_ABI_MINOR;
    out_info->name = "dummy_source";
    out_info->version = "0.1.0";
    out_info->git_hash = "protoa-dev";
    return CORE_OK;
}

CoreStatus src_init(CoreModule* self, const char* config_path) {
    auto* impl = as_impl(self);
    if (!impl) {
        return CORE_ERR_INVALID_ARG;
    }

    if (config_path && config_path[0] != '\0') {
        try {
            YAML::Node cfg = YAML::LoadFile(config_path);
            if (cfg["interval_ms"]) {
                impl->interval_ms = cfg["interval_ms"].as<uint32_t>();
            }
            if (cfg["max_packets"]) {
                impl->max_packets = cfg["max_packets"].as<uint64_t>();
            }
            if (cfg["payload_size"]) {
                impl->payload_size = cfg["payload_size"].as<size_t>();
            }
            if (cfg["packet_type"]) {
                impl->packet_type = cfg["packet_type"].as<std::string>();
            }
        } catch (const YAML::Exception&) {
            return CORE_ERR_CONFIG;
        }
    }

    impl->last_heartbeat_ns.store(now_ns());
    impl->state.store(CORE_STATE_INITIALIZED);
    return CORE_OK;
}

CoreStatus src_set_output_cb(CoreModule* self, CoreOutputCallback cb, void* bus_ctx) {
    auto* impl = as_impl(self);
    if (!impl) {
        return CORE_ERR_INVALID_ARG;
    }
    impl->output_cb = cb;
    impl->bus_ctx = bus_ctx;
    return CORE_OK;
}

CoreStatus src_start(CoreModule* self) {
    auto* impl = as_impl(self);
    if (!impl) {
        return CORE_ERR_INVALID_ARG;
    }
    if (impl->state.load() == CORE_STATE_RUNNING) {
        return CORE_OK;
    }

    impl->stop_flag.store(false);
    impl->state.store(CORE_STATE_RUNNING);
    impl->last_heartbeat_ns.store(now_ns());

    impl->worker = std::thread([impl]() {
        uint64_t seq = 1;
        while (!impl->stop_flag.load()) {
            if (impl->max_packets > 0 && seq > impl->max_packets) {
                break;
            }

            if (impl->output_cb) {
                auto* owned = new OwnedPacketData();
                owned->type = impl->packet_type;
                owned->payload.resize(impl->payload_size, static_cast<uint8_t>(seq & 0xFF));

                std::ostringstream meta;
                meta << "{\"seq\":" << seq << ",\"source\":\"dummy_source\"}";
                owned->meta_json = meta.str();

                CorePacket pkt{};
                pkt.packet_id = seq;
                pkt.timestamp_ns = now_ns();
                pkt.type = owned->type.c_str();
                pkt.data_ptr = owned->payload.data();
                pkt.data_size = owned->payload.size();
                pkt.meta_json = owned->meta_json.c_str();
                pkt.owner_ctx = owned;
                pkt.release_fn = &release_owned_packet;

                CoreStatus st = impl->output_cb(impl->bus_ctx, &pkt);
                if (st != CORE_OK) {
                    impl->error_count.fetch_add(1);
                }
            }

            impl->last_heartbeat_ns.store(now_ns());
            ++seq;
            std::this_thread::sleep_for(std::chrono::milliseconds(impl->interval_ms));
        }

        impl->state.store(CORE_STATE_STOPPED);
    });

    return CORE_OK;
}

CoreStatus src_push_input(CoreModule* /*self*/, const CorePacket* /*packet*/) {
    return CORE_OK;
}

CoreStatus src_get_health(CoreModule* self, CoreHealth* out_health) {
    auto* impl = as_impl(self);
    if (!impl || !out_health) {
        return CORE_ERR_INVALID_ARG;
    }
    std::memset(out_health, 0, sizeof(CoreHealth));
    out_health->state = impl->state.load();
    out_health->last_heartbeat_ns = impl->last_heartbeat_ns.load();
    out_health->avg_takt_ms = static_cast<double>(impl->interval_ms);
    out_health->error_count = impl->error_count.load();
    out_health->last_error = CORE_OK;
    return CORE_OK;
}

CoreStatus src_stop(CoreModule* self) {
    auto* impl = as_impl(self);
    if (!impl) {
        return CORE_ERR_INVALID_ARG;
    }
    impl->stop_flag.store(true);
    if (impl->worker.joinable()) {
        impl->worker.join();
    }
    impl->state.store(CORE_STATE_STOPPED);
    return CORE_OK;
}

void src_destroy(CoreModule* self) {
    auto* impl = as_impl(self);
    if (!impl) {
        return;
    }
    src_stop(self);
    delete impl;
}

} // namespace

extern "C" CORE_SDK_EXPORT CoreStatus core_create_module(CoreModule** out_module) {
    if (!out_module) {
        return CORE_ERR_INVALID_ARG;
    }
    auto* impl = new DummySourceImpl();
    impl->vtable.get_info = &src_get_info;
    impl->vtable.init = &src_init;
    impl->vtable.set_output_cb = &src_set_output_cb;
    impl->vtable.start = &src_start;
    impl->vtable.push_input = &src_push_input;
    impl->vtable.get_health = &src_get_health;
    impl->vtable.stop = &src_stop;
    impl->vtable.destroy = &src_destroy;
    impl->vtable.impl = impl;

    *out_module = &impl->vtable;
    return CORE_OK;
}
