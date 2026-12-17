#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"

#include "core_sdk_abi.h"

#include <yaml-cpp/yaml.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace fs = std::filesystem;

namespace {

uint64_t now_ns() {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch())
            .count());
}

bool is_supported_image(const fs::path& p) {
    std::string ext = p.extension().string();
    std::transform(ext.begin(), ext.end(), ext.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return ext == ".png" || ext == ".jpg" || ext == ".jpeg";
}

struct OwnedImagePacket {
    std::string type;
    std::string meta_json;
    unsigned char* pixels = nullptr;
};

void release_image_packet(void* owner_ctx, const CorePacket* /*packet*/) {
    auto* owned = static_cast<OwnedImagePacket*>(owner_ctx);
    if (owned) {
        if (owned->pixels) {
            stbi_image_free(owned->pixels);
        }
        delete owned;
    }
}

struct ImageReplayImpl {
    CoreModule vtable{};
    std::string input_dir = "data/input_images";
    uint32_t interval_ms = 20;

    CoreOutputCallback output_cb = nullptr;
    void* bus_ctx = nullptr;

    std::atomic<CoreModuleState> state{CORE_STATE_LOADED};
    std::atomic<uint64_t> last_heartbeat_ns{0};
    std::atomic<uint64_t> error_count{0};
    std::atomic<CoreStatus> last_error{CORE_OK};
    std::atomic<bool> stop_flag{false};
    std::thread worker;
};

ImageReplayImpl* as_impl(CoreModule* self) {
    return self ? static_cast<ImageReplayImpl*>(self->impl) : nullptr;
}

CoreStatus replay_get_info(CoreModule* self, CoreModuleInfo* out_info) {
    if (!self || !out_info) {
        return CORE_ERR_INVALID_ARG;
    }
    out_info->abi_major = CORE_SDK_ABI_MAJOR;
    out_info->abi_minor = CORE_SDK_ABI_MINOR;
    out_info->name = "image_replay";
    out_info->version = "0.1.0";
    out_info->git_hash = "protoa-phase2";
    return CORE_OK;
}

CoreStatus replay_init(CoreModule* self, const char* config_path) {
    auto* impl = as_impl(self);
    if (!impl) {
        return CORE_ERR_INVALID_ARG;
    }

    if (config_path && config_path[0] != '\0') {
        try {
            YAML::Node cfg = YAML::LoadFile(config_path);
            if (cfg["input_dir"]) {
                impl->input_dir = cfg["input_dir"].as<std::string>();
            }
            if (cfg["interval_ms"]) {
                impl->interval_ms = cfg["interval_ms"].as<uint32_t>();
            }
        } catch (const YAML::Exception&) {
            return CORE_ERR_CONFIG;
        }
    }

    impl->last_heartbeat_ns.store(now_ns());
    impl->state.store(CORE_STATE_INITIALIZED);
    return CORE_OK;
}

CoreStatus replay_set_output_cb(CoreModule* self, CoreOutputCallback cb, void* bus_ctx) {
    auto* impl = as_impl(self);
    if (!impl) {
        return CORE_ERR_INVALID_ARG;
    }
    impl->output_cb = cb;
    impl->bus_ctx = bus_ctx;
    return CORE_OK;
}

CoreStatus replay_start(CoreModule* self) {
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
        std::vector<fs::path> files;
        if (fs::exists(impl->input_dir) && fs::is_directory(impl->input_dir)) {
            for (const auto& entry : fs::directory_iterator(impl->input_dir)) {
                if (entry.is_regular_file() && is_supported_image(entry.path())) {
                    files.push_back(entry.path());
                }
            }
        }
        std::sort(files.begin(), files.end());

        uint64_t seq = 1;
        for (const auto& file_path : files) {
            if (impl->stop_flag.load()) {
                break;
            }

            int w = 0;
            int h = 0;
            int orig_c = 0;
            constexpr int desired_c = 3;
            unsigned char* pixels = stbi_load(file_path.string().c_str(), &w, &h, &orig_c, desired_c);
            if (!pixels || w <= 0 || h <= 0) {
                if (pixels) {
                    stbi_image_free(pixels);
                }
                impl->error_count.fetch_add(1);
                impl->last_error.store(CORE_ERR_CONFIG);
                continue;
            }

            if (impl->output_cb) {
                auto* owned = new OwnedImagePacket();
                owned->type = "image_rgb";
                owned->pixels = pixels;

                std::ostringstream meta;
                meta << "{\"filename\":\"" << file_path.filename().string()
                     << "\",\"width\":" << w
                     << ",\"height\":" << h
                     << ",\"channels\":" << desired_c << "}";
                owned->meta_json = meta.str();

                CorePacket pkt{};
                pkt.packet_id = seq++;
                pkt.timestamp_ns = now_ns();
                pkt.type = owned->type.c_str();
                pkt.data_ptr = owned->pixels;
                pkt.data_size = static_cast<size_t>(w) * static_cast<size_t>(h) * desired_c;
                pkt.meta_json = owned->meta_json.c_str();
                pkt.owner_ctx = owned;
                pkt.release_fn = &release_image_packet;

                CoreStatus st = impl->output_cb(impl->bus_ctx, &pkt);
                if (st != CORE_OK) {
                    impl->error_count.fetch_add(1);
                }
            } else {
                stbi_image_free(pixels);
            }

            impl->last_heartbeat_ns.store(now_ns());
            if (impl->interval_ms > 0) {
                std::this_thread::sleep_for(std::chrono::milliseconds(impl->interval_ms));
            }
        }

        impl->state.store(CORE_STATE_STOPPED);
    });

    return CORE_OK;
}

CoreStatus replay_push_input(CoreModule* /*self*/, const CorePacket* /*packet*/) {
    return CORE_OK;
}

CoreStatus replay_get_health(CoreModule* self, CoreHealth* out_health) {
    auto* impl = as_impl(self);
    if (!impl || !out_health) {
        return CORE_ERR_INVALID_ARG;
    }
    std::memset(out_health, 0, sizeof(CoreHealth));
    out_health->state = impl->state.load();
    out_health->last_heartbeat_ns = impl->last_heartbeat_ns.load();
    out_health->avg_takt_ms = static_cast<double>(impl->interval_ms);
    out_health->error_count = impl->error_count.load();
    out_health->last_error = impl->last_error.load();
    return CORE_OK;
}

CoreStatus replay_stop(CoreModule* self) {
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

void replay_destroy(CoreModule* self) {
    auto* impl = as_impl(self);
    if (!impl) {
        return;
    }
    replay_stop(self);
    delete impl;
}

} // namespace

extern "C" CORE_SDK_EXPORT CoreStatus core_create_module(CoreModule** out_module) {
    if (!out_module) {
        return CORE_ERR_INVALID_ARG;
    }
    auto* impl = new ImageReplayImpl();
    impl->vtable.get_info = &replay_get_info;
    impl->vtable.init = &replay_init;
    impl->vtable.set_output_cb = &replay_set_output_cb;
    impl->vtable.start = &replay_start;
    impl->vtable.push_input = &replay_push_input;
    impl->vtable.get_health = &replay_get_health;
    impl->vtable.stop = &replay_stop;
    impl->vtable.destroy = &replay_destroy;
    impl->vtable.impl = impl;

    *out_module = &impl->vtable;
    return CORE_OK;
}
