#include "core_sdk_abi.h"

#include <yaml-cpp/yaml.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <sstream>
#include <string>
#include <vector>

namespace {

uint64_t now_ns() {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch())
            .count());
}

bool extract_json_string(const std::string& json, const std::string& key, std::string& out) {
    std::string pat = "\"" + key + "\":\"";
    size_t pos = json.find(pat);
    if (pos == std::string::npos) {
        return false;
    }
    pos += pat.size();
    size_t end = json.find('"', pos);
    if (end == std::string::npos) {
        return false;
    }
    out = json.substr(pos, end - pos);
    return true;
}

bool extract_json_int(const std::string& json, const std::string& key, int& out) {
    std::string pat = "\"" + key + "\":";
    size_t pos = json.find(pat);
    if (pos == std::string::npos) {
        return false;
    }
    pos += pat.size();
    while (pos < json.size() && json[pos] == ' ') {
        ++pos;
    }
    try {
        out = std::stoi(json.substr(pos));
        return true;
    } catch (...) {
        return false;
    }
}

struct OwnedInspectedPacket {
    std::string type;
    std::string meta_json;
    std::vector<uint8_t> pixels;
};

void release_inspected_packet(void* owner_ctx, const CorePacket* /*packet*/) {
    delete static_cast<OwnedInspectedPacket*>(owner_ctx);
}

struct SimpleInspectorImpl {
    CoreModule vtable{};
    int threshold = 80;
    bool draw_box = true;
    int box_thickness = 3;
    std::string box_color = "green";

    CoreOutputCallback output_cb = nullptr;
    void* bus_ctx = nullptr;

    std::atomic<CoreModuleState> state{CORE_STATE_LOADED};
    std::atomic<uint64_t> last_heartbeat_ns{0};
    std::atomic<uint64_t> error_count{0};
    std::atomic<double> avg_takt_ms{0.0};
};

SimpleInspectorImpl* as_impl(CoreModule* self) {
    return self ? static_cast<SimpleInspectorImpl*>(self->impl) : nullptr;
}

void draw_rect_border(std::vector<uint8_t>& buf,
                      int w,
                      int h,
                      int c,
                      int bx,
                      int by,
                      int bw,
                      int bh,
                      int thickness,
                      uint8_t r,
                      uint8_t g,
                      uint8_t b) {
    if (bw <= 0 || bh <= 0 || c < 3) {
        return;
    }
    int x0 = (std::max)(0, bx);
    int y0 = (std::max)(0, by);
    int x1 = (std::min)(w - 1, bx + bw - 1);
    int y1 = (std::min)(h - 1, by + bh - 1);

    for (int t = 0; t < thickness; ++t) {
        int tx0 = (std::min)(x0 + t, x1);
        int tx1 = (std::max)(x1 - t, x0);
        int ty0 = (std::min)(y0 + t, y1);
        int ty1 = (std::max)(y1 - t, y0);

        for (int x = tx0; x <= tx1; ++x) {
            size_t top_idx = (static_cast<size_t>(ty0) * w + x) * c;
            buf[top_idx + 0] = r;
            buf[top_idx + 1] = g;
            buf[top_idx + 2] = b;

            size_t bot_idx = (static_cast<size_t>(ty1) * w + x) * c;
            buf[bot_idx + 0] = r;
            buf[bot_idx + 1] = g;
            buf[bot_idx + 2] = b;
        }
        for (int y = ty0; y <= ty1; ++y) {
            size_t left_idx = (static_cast<size_t>(y) * w + tx0) * c;
            buf[left_idx + 0] = r;
            buf[left_idx + 1] = g;
            buf[left_idx + 2] = b;

            size_t right_idx = (static_cast<size_t>(y) * w + tx1) * c;
            buf[right_idx + 0] = r;
            buf[right_idx + 1] = g;
            buf[right_idx + 2] = b;
        }
    }
}

CoreStatus insp_get_info(CoreModule* self, CoreModuleInfo* out_info) {
    if (!self || !out_info) {
        return CORE_ERR_INVALID_ARG;
    }
    out_info->abi_major = CORE_SDK_ABI_MAJOR;
    out_info->abi_minor = CORE_SDK_ABI_MINOR;
    out_info->name = "simple_inspector";
    out_info->version = "0.1.0";
    out_info->git_hash = "protoa-phase2";
    return CORE_OK;
}

CoreStatus insp_init(CoreModule* self, const char* config_path) {
    auto* impl = as_impl(self);
    if (!impl) {
        return CORE_ERR_INVALID_ARG;
    }

    if (config_path && config_path[0] != '\0') {
        try {
            YAML::Node cfg = YAML::LoadFile(config_path);
            if (cfg["threshold"]) {
                impl->threshold = cfg["threshold"].as<int>();
            }
            if (cfg["draw_box"]) {
                impl->draw_box = cfg["draw_box"].as<bool>();
            }
            if (cfg["box_thickness"]) {
                impl->box_thickness = cfg["box_thickness"].as<int>();
            }
            if (cfg["box_color"]) {
                impl->box_color = cfg["box_color"].as<std::string>();
            }
        } catch (const YAML::Exception&) {
            return CORE_ERR_CONFIG;
        }
    }

    impl->last_heartbeat_ns.store(now_ns());
    impl->state.store(CORE_STATE_INITIALIZED);
    return CORE_OK;
}

CoreStatus insp_set_output_cb(CoreModule* self, CoreOutputCallback cb, void* bus_ctx) {
    auto* impl = as_impl(self);
    if (!impl) {
        return CORE_ERR_INVALID_ARG;
    }
    impl->output_cb = cb;
    impl->bus_ctx = bus_ctx;
    return CORE_OK;
}

CoreStatus insp_start(CoreModule* self) {
    auto* impl = as_impl(self);
    if (!impl) {
        return CORE_ERR_INVALID_ARG;
    }
    impl->last_heartbeat_ns.store(now_ns());
    impl->state.store(CORE_STATE_RUNNING);
    return CORE_OK;
}

CoreStatus insp_push_input(CoreModule* self, const CorePacket* packet) {
    auto* impl = as_impl(self);
    if (!impl || !packet || !packet->data_ptr || packet->data_size == 0) {
        if (impl) {
            impl->error_count.fetch_add(1);
        }
        return CORE_ERR_INVALID_ARG;
    }

    auto t0 = std::chrono::steady_clock::now();

    std::string meta_str = packet->meta_json ? packet->meta_json : "";
    std::string filename = "unknown.png";
    int width = 0;
    int height = 0;
    int channels = 3;
    extract_json_string(meta_str, "filename", filename);
    extract_json_int(meta_str, "width", width);
    extract_json_int(meta_str, "height", height);
    extract_json_int(meta_str, "channels", channels);

    if (width <= 0 || height <= 0 || channels < 3 ||
        packet->data_size < static_cast<size_t>(width) * height * channels) {
        impl->error_count.fetch_add(1);
        return CORE_ERR_INVALID_ARG;
    }

    auto* owned = new OwnedInspectedPacket();
    owned->type = "image_inspected_rgb";
    const auto* src_bytes = static_cast<const uint8_t*>(packet->data_ptr);
    owned->pixels.assign(src_bytes, src_bytes + packet->data_size);

    // Detect foreground object by brightness threshold above dark conveyor belt
    int min_x = width;
    int min_y = height;
    int max_x = -1;
    int max_y = -1;

    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            size_t idx = (static_cast<size_t>(y) * width + x) * channels;
            int r = owned->pixels[idx + 0];
            int g = owned->pixels[idx + 1];
            int b = owned->pixels[idx + 2];
            int lum = (r + g + b) / 3;
            if (lum > impl->threshold) {
                if (x < min_x) min_x = x;
                if (x > max_x) max_x = x;
                if (y < min_y) min_y = y;
                if (y > max_y) max_y = y;
            }
        }
    }

    int bbox_x = 0;
    int bbox_y = 0;
    int bbox_w = 0;
    int bbox_h = 0;
    if (max_x >= min_x && max_y >= min_y) {
        bbox_x = min_x;
        bbox_y = min_y;
        bbox_w = max_x - min_x + 1;
        bbox_h = max_y - min_y + 1;

        if (impl->draw_box) {
            uint8_t br = (impl->box_color == "red") ? 255 : 0;
            uint8_t bg = (impl->box_color == "red") ? 0 : 255;
            uint8_t bb = 0;
            draw_rect_border(owned->pixels, width, height, channels,
                             bbox_x, bbox_y, bbox_w, bbox_h, impl->box_thickness, br, bg, bb);
        }
    }

    auto t1 = std::chrono::steady_clock::now();
    double process_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    impl->avg_takt_ms.store(process_ms);
    impl->last_heartbeat_ns.store(now_ns());

    std::ostringstream meta_out;
    meta_out << std::fixed << std::setprecision(3)
             << "{\"filename\":\"" << filename << "\""
             << ",\"width\":" << width
             << ",\"height\":" << height
             << ",\"channels\":" << channels
             << ",\"bbox\":{\"x\":" << bbox_x << ",\"y\":" << bbox_y
             << ",\"w\":" << bbox_w << ",\"h\":" << bbox_h << "}"
             << ",\"process_ms\":" << process_ms << "}";
    owned->meta_json = meta_out.str();

    if (impl->output_cb) {
        CorePacket out_pkt{};
        out_pkt.packet_id = packet->packet_id;
        out_pkt.timestamp_ns = now_ns();
        out_pkt.type = owned->type.c_str();
        out_pkt.data_ptr = owned->pixels.data();
        out_pkt.data_size = owned->pixels.size();
        out_pkt.meta_json = owned->meta_json.c_str();
        out_pkt.owner_ctx = owned;
        out_pkt.release_fn = &release_inspected_packet;
        return impl->output_cb(impl->bus_ctx, &out_pkt);
    }

    delete owned;
    return CORE_OK;
}

CoreStatus insp_get_health(CoreModule* self, CoreHealth* out_health) {
    auto* impl = as_impl(self);
    if (!impl || !out_health) {
        return CORE_ERR_INVALID_ARG;
    }
    std::memset(out_health, 0, sizeof(CoreHealth));
    out_health->state = impl->state.load();
    out_health->last_heartbeat_ns = impl->last_heartbeat_ns.load();
    out_health->avg_takt_ms = impl->avg_takt_ms.load();
    out_health->error_count = impl->error_count.load();
    out_health->last_error = CORE_OK;
    return CORE_OK;
}

CoreStatus insp_stop(CoreModule* self) {
    auto* impl = as_impl(self);
    if (!impl) {
        return CORE_ERR_INVALID_ARG;
    }
    impl->state.store(CORE_STATE_STOPPED);
    return CORE_OK;
}

void insp_destroy(CoreModule* self) {
    delete as_impl(self);
}

} // namespace

extern "C" CORE_SDK_EXPORT CoreStatus core_create_module(CoreModule** out_module) {
    if (!out_module) {
        return CORE_ERR_INVALID_ARG;
    }
    auto* impl = new SimpleInspectorImpl();
    impl->vtable.get_info = &insp_get_info;
    impl->vtable.init = &insp_init;
    impl->vtable.set_output_cb = &insp_set_output_cb;
    impl->vtable.start = &insp_start;
    impl->vtable.push_input = &insp_push_input;
    impl->vtable.get_health = &insp_get_health;
    impl->vtable.stop = &insp_stop;
    impl->vtable.destroy = &insp_destroy;
    impl->vtable.impl = impl;

    *out_module = &impl->vtable;
    return CORE_OK;
}
