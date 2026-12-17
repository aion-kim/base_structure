#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

#include "core_sdk_abi.h"

#include <yaml-cpp/yaml.h>

#include <atomic>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <mutex>
#include <string>

namespace fs = std::filesystem;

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

bool extract_json_double(const std::string& json, const std::string& key, double& out) {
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
        out = std::stod(json.substr(pos));
        return true;
    } catch (...) {
        return false;
    }
}

struct ResultSaverImpl {
    CoreModule vtable{};
    std::string output_dir = "output/images";
    std::string csv_path = "output/results.csv";

    std::mutex io_mutex;
    std::ofstream csv_stream;

    std::atomic<CoreModuleState> state{CORE_STATE_LOADED};
    std::atomic<uint64_t> last_heartbeat_ns{0};
    std::atomic<uint64_t> error_count{0};
    std::atomic<CoreStatus> last_error{CORE_OK};
};

ResultSaverImpl* as_impl(CoreModule* self) {
    return self ? static_cast<ResultSaverImpl*>(self->impl) : nullptr;
}

CoreStatus saver_get_info(CoreModule* self, CoreModuleInfo* out_info) {
    if (!self || !out_info) {
        return CORE_ERR_INVALID_ARG;
    }
    out_info->abi_major = CORE_SDK_ABI_MAJOR;
    out_info->abi_minor = CORE_SDK_ABI_MINOR;
    out_info->name = "result_saver";
    out_info->version = "0.1.0";
    out_info->git_hash = "protoa-phase2";
    return CORE_OK;
}

CoreStatus saver_init(CoreModule* self, const char* config_path) {
    auto* impl = as_impl(self);
    if (!impl) {
        return CORE_ERR_INVALID_ARG;
    }

    if (config_path && config_path[0] != '\0') {
        try {
            YAML::Node cfg = YAML::LoadFile(config_path);
            if (cfg["output_dir"]) {
                impl->output_dir = cfg["output_dir"].as<std::string>();
            }
            if (cfg["csv_path"]) {
                impl->csv_path = cfg["csv_path"].as<std::string>();
            }
        } catch (const YAML::Exception&) {
            return CORE_ERR_CONFIG;
        }
    }

    std::error_code ec;
    fs::create_directories(impl->output_dir, ec);
    fs::path csv_p(impl->csv_path);
    if (csv_p.has_parent_path()) {
        fs::create_directories(csv_p.parent_path(), ec);
    }

    impl->csv_stream.open(impl->csv_path, std::ios::trunc);
    if (!impl->csv_stream.is_open()) {
        return CORE_ERR_CONFIG;
    }
    impl->csv_stream << "packet_id,filename,width,height,bbox_x,bbox_y,bbox_w,bbox_h,process_ms\n";
    impl->csv_stream.flush();

    impl->last_heartbeat_ns.store(now_ns());
    impl->state.store(CORE_STATE_INITIALIZED);
    return CORE_OK;
}

CoreStatus saver_set_output_cb(CoreModule* /*self*/, CoreOutputCallback /*cb*/, void* /*bus_ctx*/) {
    return CORE_OK;
}

CoreStatus saver_start(CoreModule* self) {
    auto* impl = as_impl(self);
    if (!impl) {
        return CORE_ERR_INVALID_ARG;
    }
    impl->last_heartbeat_ns.store(now_ns());
    impl->state.store(CORE_STATE_RUNNING);
    return CORE_OK;
}

CoreStatus saver_push_input(CoreModule* self, const CorePacket* packet) {
    auto* impl = as_impl(self);
    if (!impl || !packet || !packet->data_ptr || packet->data_size == 0) {
        if (impl) {
            impl->error_count.fetch_add(1);
        }
        return CORE_ERR_INVALID_ARG;
    }

    std::string meta_str = packet->meta_json ? packet->meta_json : "";
    std::string filename = "packet_" + std::to_string(packet->packet_id) + ".png";
    int width = 0;
    int height = 0;
    int channels = 3;
    int bx = 0;
    int by = 0;
    int bw = 0;
    int bh = 0;
    double process_ms = 0.0;

    extract_json_string(meta_str, "filename", filename);
    extract_json_int(meta_str, "width", width);
    extract_json_int(meta_str, "height", height);
    extract_json_int(meta_str, "channels", channels);
    extract_json_int(meta_str, "x", bx);
    extract_json_int(meta_str, "y", by);
    extract_json_int(meta_str, "w", bw);
    extract_json_int(meta_str, "h", bh);
    extract_json_double(meta_str, "process_ms", process_ms);

    if (width <= 0 || height <= 0 || channels < 3) {
        impl->error_count.fetch_add(1);
        return CORE_ERR_INVALID_ARG;
    }

    fs::path out_img = fs::path(impl->output_dir) / ("proc_" + fs::path(filename).filename().string());
    out_img.replace_extension(".png");

    std::lock_guard<std::mutex> lock(impl->io_mutex);
    int ok = stbi_write_png(out_img.string().c_str(),
                            width,
                            height,
                            channels,
                            packet->data_ptr,
                            width * channels);
    if (!ok) {
        impl->error_count.fetch_add(1);
        impl->last_error.store(CORE_ERR_INTERNAL);
        return CORE_ERR_INTERNAL;
    }

    if (impl->csv_stream.is_open()) {
        impl->csv_stream << packet->packet_id << ","
                         << filename << ","
                         << width << ","
                         << height << ","
                         << bx << ","
                         << by << ","
                         << bw << ","
                         << bh << ","
                         << std::fixed << std::setprecision(3) << process_ms << "\n";
        impl->csv_stream.flush();
    }

    impl->last_heartbeat_ns.store(now_ns());
    return CORE_OK;
}

CoreStatus saver_get_health(CoreModule* self, CoreHealth* out_health) {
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
    return CORE_OK;
}

CoreStatus saver_stop(CoreModule* self) {
    auto* impl = as_impl(self);
    if (!impl) {
        return CORE_ERR_INVALID_ARG;
    }
    std::lock_guard<std::mutex> lock(impl->io_mutex);
    if (impl->csv_stream.is_open()) {
        impl->csv_stream.flush();
        impl->csv_stream.close();
    }
    impl->state.store(CORE_STATE_STOPPED);
    return CORE_OK;
}

void saver_destroy(CoreModule* self) {
    auto* impl = as_impl(self);
    if (!impl) {
        return;
    }
    saver_stop(self);
    delete impl;
}

} // namespace

extern "C" CORE_SDK_EXPORT CoreStatus core_create_module(CoreModule** out_module) {
    if (!out_module) {
        return CORE_ERR_INVALID_ARG;
    }
    auto* impl = new ResultSaverImpl();
    impl->vtable.get_info = &saver_get_info;
    impl->vtable.init = &saver_init;
    impl->vtable.set_output_cb = &saver_set_output_cb;
    impl->vtable.start = &saver_start;
    impl->vtable.push_input = &saver_push_input;
    impl->vtable.get_health = &saver_get_health;
    impl->vtable.stop = &saver_stop;
    impl->vtable.destroy = &saver_destroy;
    impl->vtable.impl = impl;

    *out_module = &impl->vtable;
    return CORE_OK;
}
