#include "core_sdk_abi.h"

#include <yaml-cpp/yaml.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace {

uint64_t now_ns() {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch())
            .count());
}

struct Detection {
    int class_id = 0;
    std::string label = "object";
    double score = 0.0;
    int bx = 0, by = 0, bw = 0, bh = 0;
    std::vector<std::pair<int, int>> polygon;
};

bool extract_json_string(const std::string& json, const std::string& key, std::string& out) {
    std::string pat = "\"" + key + "\":\"";
    size_t pos = json.find(pat);
    if (pos == std::string::npos) return false;
    pos += pat.size();
    size_t end = json.find('"', pos);
    if (end == std::string::npos) return false;
    out = json.substr(pos, end - pos);
    return true;
}

bool extract_json_int(const std::string& json, const std::string& key, int& out) {
    std::string pat = "\"" + key + "\":";
    size_t pos = json.find(pat);
    if (pos == std::string::npos) return false;
    pos += pat.size();
    while (pos < json.size() && json[pos] == ' ') ++pos;
    try {
        out = std::stoi(json.substr(pos));
        return true;
    } catch (...) {
        return false;
    }
}

std::vector<int> parse_int_list(const std::string& s) {
    std::vector<int> nums;
    size_t i = 0;
    while (i < s.size()) {
        if (s[i] == '-' || (s[i] >= '0' && s[i] <= '9')) {
            size_t end = i;
            nums.push_back(std::stoi(s.substr(i), &end));
            i += end;
        } else {
            ++i;
        }
    }
    return nums;
}

std::vector<Detection> parse_detections(const std::string& json) {
    std::vector<Detection> dets;
    size_t arr_pos = json.find("\"detections\"");
    if (arr_pos == std::string::npos) return dets;
    size_t bracket = json.find('[', arr_pos);
    if (bracket == std::string::npos) return dets;

    // Find matching closing bracket of detections array
    int depth = 0;
    size_t arr_end = std::string::npos;
    for (size_t i = bracket; i < json.size(); ++i) {
        if (json[i] == '[') ++depth;
        else if (json[i] == ']') {
            --depth;
            if (depth == 0) {
                arr_end = i;
                break;
            }
        }
    }
    if (arr_end == std::string::npos) return dets;

    size_t pos = bracket + 1;
    while (pos < arr_end) {
        size_t obj_start = json.find('{', pos);
        if (obj_start == std::string::npos || obj_start >= arr_end) break;
        int obj_depth = 0;
        size_t obj_end = std::string::npos;
        for (size_t i = obj_start; i < arr_end; ++i) {
            if (json[i] == '{') ++obj_depth;
            else if (json[i] == '}') {
                --obj_depth;
                if (obj_depth == 0) {
                    obj_end = i;
                    break;
                }
            }
        }
        if (obj_end == std::string::npos) break;

        std::string obj = json.substr(obj_start, obj_end - obj_start + 1);
        Detection d;
        extract_json_int(obj, "class_id", d.class_id);
        extract_json_string(obj, "class", d.label);

        size_t bbox_pos = obj.find("\"bbox\"");
        if (bbox_pos != std::string::npos) {
            size_t b0 = obj.find('[', bbox_pos);
            size_t b1 = obj.find(']', b0);
            if (b0 != std::string::npos && b1 != std::string::npos) {
                auto vals = parse_int_list(obj.substr(b0 + 1, b1 - b0 - 1));
                if (vals.size() >= 4) {
                    d.bx = vals[0];
                    d.by = vals[1];
                    d.bw = vals[2];
                    d.bh = vals[3];
                }
            }
        }

        size_t poly_pos = obj.find("\"polygon\"");
        if (poly_pos != std::string::npos) {
            size_t p0 = obj.find('[', poly_pos);
            if (p0 != std::string::npos) {
                int pdepth = 0;
                size_t p1 = std::string::npos;
                for (size_t i = p0; i < obj.size(); ++i) {
                    if (obj[i] == '[') ++pdepth;
                    else if (obj[i] == ']') {
                        --pdepth;
                        if (pdepth == 0) {
                            p1 = i;
                            break;
                        }
                    }
                }
                if (p1 != std::string::npos) {
                    auto vals = parse_int_list(obj.substr(p0 + 1, p1 - p0 - 1));
                    for (size_t k = 0; k + 1 < vals.size(); k += 2) {
                        d.polygon.emplace_back(vals[k], vals[k + 1]);
                    }
                }
            }
        }

        dets.push_back(std::move(d));
        pos = obj_end + 1;
    }

    return dets;
}

void blend_pixel(std::vector<uint8_t>& buf,
                 int w,
                 int h,
                 int c,
                 int x,
                 int y,
                 uint8_t r,
                 uint8_t g,
                 uint8_t b,
                 double alpha) {
    if (x < 0 || x >= w || y < 0 || y >= h || c < 3) return;
    size_t idx = (static_cast<size_t>(y) * w + x) * c;
    buf[idx + 0] = static_cast<uint8_t>(buf[idx + 0] * (1.0 - alpha) + r * alpha);
    buf[idx + 1] = static_cast<uint8_t>(buf[idx + 1] * (1.0 - alpha) + g * alpha);
    buf[idx + 2] = static_cast<uint8_t>(buf[idx + 2] * (1.0 - alpha) + b * alpha);
}

void draw_line(std::vector<uint8_t>& buf,
               int w,
               int h,
               int c,
               int x0,
               int y0,
               int x1,
               int y1,
               uint8_t r,
               uint8_t g,
               uint8_t b) {
    int dx = std::abs(x1 - x0);
    int sx = (x0 < x1) ? 1 : -1;
    int dy = -std::abs(y1 - y0);
    int sy = (y0 < y1) ? 1 : -1;
    int err = dx + dy;
    while (true) {
        blend_pixel(buf, w, h, c, x0, y0, r, g, b, 1.0);
        blend_pixel(buf, w, h, c, x0 + 1, y0, r, g, b, 1.0);
        if (x0 == x1 && y0 == y1) break;
        int e2 = 2 * err;
        if (e2 >= dy) {
            err += dy;
            x0 += sx;
        }
        if (e2 <= dx) {
            err += dx;
            y0 += sy;
        }
    }
}

void fill_polygon_alpha(std::vector<uint8_t>& buf,
                        int w,
                        int h,
                        int c,
                        const std::vector<std::pair<int, int>>& poly,
                        uint8_t r,
                        uint8_t g,
                        uint8_t b,
                        double alpha) {
    if (poly.size() < 3) return;
    int min_y = h - 1, max_y = 0;
    for (const auto& pt : poly) {
        min_y = (std::min)(min_y, pt.second);
        max_y = (std::max)(max_y, pt.second);
    }
    min_y = (std::max)(0, min_y);
    max_y = (std::min)(h - 1, max_y);

    std::vector<int> node_x;
    for (int y = min_y; y <= max_y; ++y) {
        node_x.clear();
        size_t j = poly.size() - 1;
        for (size_t i = 0; i < poly.size(); ++i) {
            int yi = poly[i].second;
            int yj = poly[j].second;
            if ((yi < y && yj >= y) || (yj < y && yi >= y)) {
                int xi = poly[i].first;
                int xj = poly[j].first;
                int x = xi + (y - yi) * (xj - xi) / (yj - yi);
                node_x.push_back(x);
            }
            j = i;
        }
        std::sort(node_x.begin(), node_x.end());
        for (size_t i = 0; i + 1 < node_x.size(); i += 2) {
            int x_start = (std::max)(0, node_x[i]);
            int x_end = (std::min)(w - 1, node_x[i + 1]);
            for (int x = x_start; x <= x_end; ++x) {
                blend_pixel(buf, w, h, c, x, y, r, g, b, alpha);
            }
        }
    }
}

void draw_rect(std::vector<uint8_t>& buf,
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
    if (bw <= 0 || bh <= 0) return;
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
            blend_pixel(buf, w, h, c, x, ty0, r, g, b, 1.0);
            blend_pixel(buf, w, h, c, x, ty1, r, g, b, 1.0);
        }
        for (int y = ty0; y <= ty1; ++y) {
            blend_pixel(buf, w, h, c, tx0, y, r, g, b, 1.0);
            blend_pixel(buf, w, h, c, tx1, y, r, g, b, 1.0);
        }
    }
}

struct OwnedVisualizedPacket {
    std::string type;
    std::string meta_json;
    std::vector<uint8_t> pixels;
};

void release_visualized_packet(void* owner_ctx, const CorePacket* /*packet*/) {
    delete static_cast<OwnedVisualizedPacket*>(owner_ctx);
}

struct CppVisualizerImpl {
    CoreModule vtable{};
    bool draw_bbox = true;
    bool draw_polygon = true;
    double polygon_alpha = 0.28;
    int box_thickness = 2;

    CoreOutputCallback output_cb = nullptr;
    void* bus_ctx = nullptr;

    std::atomic<CoreModuleState> state{CORE_STATE_LOADED};
    std::atomic<uint64_t> last_heartbeat_ns{0};
    std::atomic<uint64_t> error_count{0};
    std::atomic<double> avg_takt_ms{0.0};
};

CppVisualizerImpl* as_impl(CoreModule* self) {
    return self ? static_cast<CppVisualizerImpl*>(self->impl) : nullptr;
}

CoreStatus vis_get_info(CoreModule* self, CoreModuleInfo* out_info) {
    if (!self || !out_info) return CORE_ERR_INVALID_ARG;
    out_info->abi_major = CORE_SDK_ABI_MAJOR;
    out_info->abi_minor = CORE_SDK_ABI_MINOR;
    out_info->name = "cpp_visualizer";
    out_info->version = "0.1.0";
    out_info->git_hash = "protoa-infer";
    return CORE_OK;
}

CoreStatus vis_init(CoreModule* self, const char* config_path) {
    auto* impl = as_impl(self);
    if (!impl) return CORE_ERR_INVALID_ARG;

    if (config_path && config_path[0] != '\0') {
        try {
            YAML::Node cfg = YAML::LoadFile(config_path);
            if (cfg["draw_bbox"]) impl->draw_bbox = cfg["draw_bbox"].as<bool>();
            if (cfg["draw_polygon"]) impl->draw_polygon = cfg["draw_polygon"].as<bool>();
            if (cfg["polygon_alpha"]) impl->polygon_alpha = cfg["polygon_alpha"].as<double>();
            if (cfg["box_thickness"]) impl->box_thickness = cfg["box_thickness"].as<int>();
        } catch (const YAML::Exception&) {
            return CORE_ERR_CONFIG;
        }
    }

    impl->last_heartbeat_ns.store(now_ns());
    impl->state.store(CORE_STATE_INITIALIZED);
    return CORE_OK;
}

CoreStatus vis_set_output_cb(CoreModule* self, CoreOutputCallback cb, void* bus_ctx) {
    auto* impl = as_impl(self);
    if (!impl) return CORE_ERR_INVALID_ARG;
    impl->output_cb = cb;
    impl->bus_ctx = bus_ctx;
    return CORE_OK;
}

CoreStatus vis_start(CoreModule* self) {
    auto* impl = as_impl(self);
    if (!impl) return CORE_ERR_INVALID_ARG;
    impl->last_heartbeat_ns.store(now_ns());
    impl->state.store(CORE_STATE_RUNNING);
    return CORE_OK;
}

CoreStatus vis_push_input(CoreModule* self, const CorePacket* packet) {
    auto* impl = as_impl(self);
    if (!impl || !packet || !packet->data_ptr || packet->data_size == 0) {
        if (impl) impl->error_count.fetch_add(1);
        return CORE_ERR_INVALID_ARG;
    }

    auto t0 = std::chrono::steady_clock::now();

    std::string meta_str = packet->meta_json ? packet->meta_json : "";
    std::string filename = "unknown.png";
    int width = 0, height = 0, channels = 3;
    extract_json_string(meta_str, "filename", filename);
    extract_json_int(meta_str, "width", width);
    extract_json_int(meta_str, "height", height);
    extract_json_int(meta_str, "channels", channels);

    if (width <= 0 || height <= 0 || channels < 3 ||
        packet->data_size < static_cast<size_t>(width) * height * channels) {
        impl->error_count.fetch_add(1);
        return CORE_ERR_INVALID_ARG;
    }

    auto* owned = new OwnedVisualizedPacket();
    owned->type = "image_visualized_rgb";
    const auto* src_bytes = static_cast<const uint8_t*>(packet->data_ptr);
    owned->pixels.assign(src_bytes, src_bytes + packet->data_size);

    std::vector<Detection> dets = parse_detections(meta_str);

    static const uint8_t palette[4][3] = {
        {0, 220, 255},   // cyan
        {255, 60, 200},  // magenta
        {255, 220, 0},   // yellow
        {80, 255, 80},   // lime
    };

    for (const auto& d : dets) {
        const auto& col = palette[static_cast<size_t>(d.class_id) % 4];
        if (impl->draw_polygon && d.polygon.size() >= 3) {
            fill_polygon_alpha(owned->pixels, width, height, channels,
                               d.polygon, col[0], col[1], col[2], impl->polygon_alpha);
            for (size_t i = 0; i < d.polygon.size(); ++i) {
                const auto& p0 = d.polygon[i];
                const auto& p1 = d.polygon[(i + 1) % d.polygon.size()];
                draw_line(owned->pixels, width, height, channels,
                          p0.first, p0.second, p1.first, p1.second, col[0], col[1], col[2]);
            }
        }
        if (impl->draw_bbox && d.bw > 0 && d.bh > 0) {
            draw_rect(owned->pixels, width, height, channels,
                      d.bx, d.by, d.bw, d.bh, impl->box_thickness, col[0], col[1], col[2]);
        }
    }

    auto t1 = std::chrono::steady_clock::now();
    double process_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    impl->avg_takt_ms.store(process_ms);
    impl->last_heartbeat_ns.store(now_ns());

    int primary_x = dets.empty() ? 0 : dets[0].bx;
    int primary_y = dets.empty() ? 0 : dets[0].by;
    int primary_w = dets.empty() ? 0 : dets[0].bw;
    int primary_h = dets.empty() ? 0 : dets[0].bh;

    std::ostringstream meta_out;
    meta_out << std::fixed << std::setprecision(3)
             << "{\"filename\":\"" << filename << "\""
             << ",\"width\":" << width
             << ",\"height\":" << height
             << ",\"channels\":" << channels
             << ",\"detections_count\":" << dets.size()
             << ",\"bbox\":{\"x\":" << primary_x << ",\"y\":" << primary_y
             << ",\"w\":" << primary_w << ",\"h\":" << primary_h << "}"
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
        out_pkt.release_fn = &release_visualized_packet;
        return impl->output_cb(impl->bus_ctx, &out_pkt);
    }

    delete owned;
    return CORE_OK;
}

CoreStatus vis_get_health(CoreModule* self, CoreHealth* out_health) {
    auto* impl = as_impl(self);
    if (!impl || !out_health) return CORE_ERR_INVALID_ARG;
    std::memset(out_health, 0, sizeof(CoreHealth));
    out_health->state = impl->state.load();
    out_health->last_heartbeat_ns = impl->last_heartbeat_ns.load();
    out_health->avg_takt_ms = impl->avg_takt_ms.load();
    out_health->error_count = impl->error_count.load();
    out_health->last_error = CORE_OK;
    return CORE_OK;
}

CoreStatus vis_stop(CoreModule* self) {
    auto* impl = as_impl(self);
    if (!impl) return CORE_ERR_INVALID_ARG;
    impl->state.store(CORE_STATE_STOPPED);
    return CORE_OK;
}

void vis_destroy(CoreModule* self) {
    delete as_impl(self);
}

} // namespace

extern "C" CORE_SDK_EXPORT CoreStatus core_create_module(CoreModule** out_module) {
    if (!out_module) return CORE_ERR_INVALID_ARG;
    auto* impl = new CppVisualizerImpl();
    impl->vtable.get_info = &vis_get_info;
    impl->vtable.init = &vis_init;
    impl->vtable.set_output_cb = &vis_set_output_cb;
    impl->vtable.start = &vis_start;
    impl->vtable.push_input = &vis_push_input;
    impl->vtable.get_health = &vis_get_health;
    impl->vtable.stop = &vis_stop;
    impl->vtable.destroy = &vis_destroy;
    impl->vtable.impl = impl;

    *out_module = &impl->vtable;
    return CORE_OK;
}
