#include "core_sdk_abi.h"

#include <NvInfer.h>
#include <NvOnnxParser.h>
#include <cuda_runtime_api.h>
#include <yaml-cpp/yaml.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace fs = std::filesystem;

namespace {

uint64_t now_ns() {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch())
            .count());
}

class TrtLogger : public nvinfer1::ILogger {
public:
    void log(Severity severity, const char* msg) noexcept override {
        if (severity <= Severity::kWARNING) {
            const char* tag = (severity == Severity::kINTERNAL_ERROR || severity == Severity::kERROR)
                                  ? "ERROR"
                                  : "WARN";
            std::cerr << "[cpp_trt_inferencer][TRT " << tag << "] " << (msg ? msg : "") << "\n";
        }
    }
};

struct OwnedTrtPacket {
    std::string type;
    std::string meta_json;
    std::vector<uint8_t> pixels;
};

void release_trt_packet(void* owner_ctx, const CorePacket* /*packet*/) {
    delete static_cast<OwnedTrtPacket*>(owner_ctx);
}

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

struct DetectionCand {
    float x1 = 0.0f;
    float y1 = 0.0f;
    float x2 = 0.0f;
    float y2 = 0.0f;
    float score = 0.0f;
    int class_id = 0;
    int anchor_idx = 0;
};

struct DetectionOut {
    int class_id = 0;
    std::string label;
    float score = 0.0f;
    int bx = 0, by = 0, bw = 0, bh = 0;
    std::vector<std::pair<int, int>> polygon;
};

float compute_iou(const DetectionCand& a, const DetectionCand& b) {
    float xx1 = (std::max)(a.x1, b.x1);
    float yy1 = (std::max)(a.y1, b.y1);
    float xx2 = (std::min)(a.x2, b.x2);
    float yy2 = (std::min)(a.y2, b.y2);
    float w = (std::max)(0.0f, xx2 - xx1);
    float h = (std::max)(0.0f, yy2 - yy1);
    float inter = w * h;
    float area_a = (std::max)(0.0f, a.x2 - a.x1) * (std::max)(0.0f, a.y2 - a.y1);
    float area_b = (std::max)(0.0f, b.x2 - b.x1) * (std::max)(0.0f, b.y2 - b.y1);
    float denom = area_a + area_b - inter;
    return denom > 1e-6f ? (inter / denom) : 0.0f;
}

inline float fast_sigmoid(float x) {
    if (x < -60.0f) return 0.0f;
    if (x > 60.0f) return 1.0f;
    return 1.0f / (1.0f + std::exp(-x));
}

// Compute convex hull (Andrew's monotone chain) as clean, fast, self-intersection-free polygon
// from foreground mask boundary points.
std::vector<std::pair<int, int>> compute_convex_hull(std::vector<std::pair<int, int>>& pts) {
    if (pts.size() <= 3) return pts;
    std::sort(pts.begin(), pts.end());
    pts.erase(std::unique(pts.begin(), pts.end()), pts.end());
    if (pts.size() <= 3) return pts;

    auto cross = [](const std::pair<int, int>& O,
                    const std::pair<int, int>& A,
                    const std::pair<int, int>& B) -> int64_t {
        return static_cast<int64_t>(A.first - O.first) * (B.second - O.second) -
               static_cast<int64_t>(A.second - O.second) * (B.first - O.first);
    };

    std::vector<std::pair<int, int>> hull;
    hull.reserve(pts.size() * 2);
    for (const auto& p : pts) {
        while (hull.size() >= 2 && cross(hull[hull.size() - 2], hull.back(), p) <= 0) {
            hull.pop_back();
        }
        hull.push_back(p);
    }
    size_t lower_size = hull.size() + 1;
    for (auto it = pts.rbegin(); it != pts.rend(); ++it) {
        while (hull.size() >= lower_size && cross(hull[hull.size() - 2], hull.back(), *it) <= 0) {
            hull.pop_back();
        }
        hull.push_back(*it);
    }
    if (!hull.empty()) hull.pop_back();
    return hull;
}

// Bilinear letterbox RGB (HWC uint8) -> NCHW float32 in [0, 1]
void letterbox_rgb_to_nchw(const uint8_t* src,
                           int src_w,
                           int src_h,
                           int src_c,
                           int dst_w,
                           int dst_h,
                           float* dst_nchw,
                           float& out_ratio,
                           float& out_dw,
                           float& out_dh) {
    float r = (std::min)(static_cast<float>(dst_h) / src_h, static_cast<float>(dst_w) / src_w);
    int new_w = static_cast<int>(std::round(src_w * r));
    int new_h = static_cast<int>(std::round(src_h * r));
    float dw = (dst_w - new_w) * 0.5f;
    float dh = (dst_h - new_h) * 0.5f;
    int left = static_cast<int>(std::round(dw - 0.1f));
    int top = static_cast<int>(std::round(dh - 0.1f));

    out_ratio = r;
    out_dw = dw;
    out_dh = dh;

    const size_t plane = static_cast<size_t>(dst_w) * dst_h;
    const float pad_val = 114.0f / 255.0f;
    std::fill(dst_nchw, dst_nchw + 3 * plane, pad_val);

    const float scale_x = static_cast<float>(src_w) / new_w;
    const float scale_y = static_cast<float>(src_h) / new_h;
    const float inv255 = 1.0f / 255.0f;

    float* dst_r = dst_nchw;
    float* dst_g = dst_nchw + plane;
    float* dst_b = dst_nchw + 2 * plane;

    if (new_w == src_w && new_h == src_h && left == 0 && top == 0) {
        for (int y = 0; y < src_h; ++y) {
            const uint8_t* row = src + static_cast<size_t>(y) * src_w * src_c;
            size_t row_off = static_cast<size_t>(y) * dst_w;
            for (int x = 0; x < src_w; ++x) {
                const uint8_t* px = row + x * src_c;
                dst_r[row_off + x] = px[0] * inv255;
                dst_g[row_off + x] = px[1] * inv255;
                dst_b[row_off + x] = px[2] * inv255;
            }
        }
        return;
    }

    for (int y = 0; y < new_h; ++y) {
        int dy = top + y;
        if (dy < 0 || dy >= dst_h) continue;
        float fy = (y + 0.5f) * scale_y - 0.5f;
        int y0 = (std::max)(0, (std::min)(src_h - 1, static_cast<int>(std::floor(fy))));
        int y1 = (std::min)(src_h - 1, y0 + 1);
        float wy1 = (std::max)(0.0f, (std::min)(1.0f, fy - y0));
        float wy0 = 1.0f - wy1;

        size_t dst_row = static_cast<size_t>(dy) * dst_w;
        const uint8_t* row0 = src + static_cast<size_t>(y0) * src_w * src_c;
        const uint8_t* row1 = src + static_cast<size_t>(y1) * src_w * src_c;

        for (int x = 0; x < new_w; ++x) {
            int dx = left + x;
            if (dx < 0 || dx >= dst_w) continue;
            float fx = (x + 0.5f) * scale_x - 0.5f;
            int x0 = (std::max)(0, (std::min)(src_w - 1, static_cast<int>(std::floor(fx))));
            int x1 = (std::min)(src_w - 1, x0 + 1);
            float wx1 = (std::max)(0.0f, (std::min)(1.0f, fx - x0));
            float wx0 = 1.0f - wx1;

            const uint8_t* p00 = row0 + x0 * src_c;
            const uint8_t* p01 = row0 + x1 * src_c;
            const uint8_t* p10 = row1 + x0 * src_c;
            const uint8_t* p11 = row1 + x1 * src_c;

            float w00 = wy0 * wx0;
            float w01 = wy0 * wx1;
            float w10 = wy1 * wx0;
            float w11 = wy1 * wx1;

            dst_r[dst_row + dx] = (w00 * p00[0] + w01 * p01[0] + w10 * p10[0] + w11 * p11[0]) * inv255;
            dst_g[dst_row + dx] = (w00 * p00[1] + w01 * p01[1] + w10 * p10[1] + w11 * p11[1]) * inv255;
            dst_b[dst_row + dx] = (w00 * p00[2] + w01 * p01[2] + w10 * p10[2] + w11 * p11[2]) * inv255;
        }
    }
}

struct CppTrtInferencerImpl {
    CoreModule vtable{};
    TrtLogger logger;

    std::string onnx_path = "models/yolov11l_260523_latest_site_model.onnx";
    std::string engine_path = "runtime/trt_cache/yolov11l_fp16.engine";
    bool fp16 = true;
    int gpu_device_id = 0;
    float conf_thres = 0.25f;
    float iou_thres = 0.45f;
    bool enable_warmup = true;
    std::unordered_map<int, std::string> class_names;

    CoreOutputCallback output_cb = nullptr;
    void* bus_ctx = nullptr;

    // TensorRT runtime objects (declaration order matters for safe destruction)
    std::unique_ptr<nvinfer1::IRuntime> runtime;
    std::unique_ptr<nvinfer1::ICudaEngine> engine;
    std::unique_ptr<nvinfer1::IExecutionContext> context;
    cudaStream_t stream = nullptr;

    std::string input_name;
    std::string output0_name;
    std::string output1_name;

    int input_w = 640;
    int input_h = 640;
    int out0_channels = 45;
    int out0_anchors = 8400;
    int num_masks = 32;
    int proto_h = 160;
    int proto_w = 160;
    int num_classes = 9;

    void* d_input = nullptr;
    void* d_output0 = nullptr;
    void* d_output1 = nullptr;

    std::vector<float> h_input;
    std::vector<float> h_output0;
    std::vector<float> h_output1;

    std::mutex infer_mutex;
    std::atomic<CoreModuleState> state{CORE_STATE_LOADED};
    std::atomic<CoreStatus> last_error{CORE_OK};
    std::atomic<uint64_t> last_heartbeat_ns{0};
    std::atomic<uint64_t> error_count{0};
    std::atomic<double> avg_takt_ms{0.0};
    uint64_t total_frames = 0;
    double total_infer_ms = 0.0;
    std::mutex err_msg_mutex;
    std::string last_error_msg;

    void set_estop(const std::string& msg) {
        error_count.fetch_add(1);
        last_error.store(CORE_ERR_FATAL_ESTOP);
        state.store(CORE_STATE_ESTOP);
        std::lock_guard<std::mutex> lock(err_msg_mutex);
        last_error_msg = msg;
    }

    void release_cuda_resources() {
        if (d_input) { cudaFree(d_input); d_input = nullptr; }
        if (d_output0) { cudaFree(d_output0); d_output0 = nullptr; }
        if (d_output1) { cudaFree(d_output1); d_output1 = nullptr; }
        if (stream) { cudaStreamDestroy(stream); stream = nullptr; }
        context.reset();
        engine.reset();
        runtime.reset();
    }

    ~CppTrtInferencerImpl() {
        release_cuda_resources();
    }
};

CppTrtInferencerImpl* as_impl(CoreModule* self) {
    return self ? static_cast<CppTrtInferencerImpl*>(self->impl) : nullptr;
}

bool build_and_save_engine(CppTrtInferencerImpl* impl, std::vector<char>& out_plan, std::string& out_err) {
    if (!fs::exists(impl->onnx_path)) {
        out_err = "ONNX file not found: " + impl->onnx_path;
        return false;
    }

    std::cout << "[cpp_trt_inferencer] Building TensorRT engine from " << impl->onnx_path
              << " (fp16=" << (impl->fp16 ? "true" : "false") << ")...\n";

    std::unique_ptr<nvinfer1::IBuilder> builder(nvinfer1::createInferBuilder(impl->logger));
    if (!builder) {
        out_err = "createInferBuilder failed";
        return false;
    }

    std::unique_ptr<nvinfer1::INetworkDefinition> network(builder->createNetworkV2(0U));
    if (!network) {
        out_err = "createNetworkV2 failed";
        return false;
    }

    std::unique_ptr<nvonnxparser::IParser> parser(nvonnxparser::createParser(*network, impl->logger));
    if (!parser) {
        out_err = "createParser failed";
        return false;
    }

    if (!parser->parseFromFile(impl->onnx_path.c_str(),
                               static_cast<int>(nvinfer1::ILogger::Severity::kWARNING))) {
        out_err = "Failed to parse ONNX file: " + impl->onnx_path;
        return false;
    }

    std::unique_ptr<nvinfer1::IBuilderConfig> cfg(builder->createBuilderConfig());
    if (!cfg) {
        out_err = "createBuilderConfig failed";
        return false;
    }
    cfg->setMemoryPoolLimit(nvinfer1::MemoryPoolType::kWORKSPACE, 1ULL << 30);
    if (impl->fp16 && builder->platformHasFastFp16()) {
        cfg->setFlag(nvinfer1::BuilderFlag::kFP16);
    }

    std::unique_ptr<nvinfer1::IHostMemory> serialized(builder->buildSerializedNetwork(*network, *cfg));
    if (!serialized || serialized->size() == 0) {
        out_err = "buildSerializedNetwork failed";
        return false;
    }

    out_plan.resize(serialized->size());
    std::memcpy(out_plan.data(), serialized->data(), serialized->size());

    if (!impl->engine_path.empty()) {
        std::error_code ec;
        fs::path ep(impl->engine_path);
        if (ep.has_parent_path()) {
            fs::create_directories(ep.parent_path(), ec);
        }
        std::ofstream ofs(ep, std::ios::binary | std::ios::trunc);
        if (ofs.is_open()) {
            ofs.write(out_plan.data(), static_cast<std::streamsize>(out_plan.size()));
            ofs.flush();
            std::cout << "[cpp_trt_inferencer] Cached TensorRT engine to " << impl->engine_path
                      << " (" << out_plan.size() << " bytes)\n";
        }
    }

    return true;
}

bool load_or_build_engine(CppTrtInferencerImpl* impl, std::string& out_err) {
    impl->runtime.reset(nvinfer1::createInferRuntime(impl->logger));
    if (!impl->runtime) {
        out_err = "createInferRuntime failed";
        return false;
    }

    // 1. Try deserializing cached engine
    if (!impl->engine_path.empty() && fs::exists(impl->engine_path)) {
        std::ifstream ifs(impl->engine_path, std::ios::binary | std::ios::ate);
        if (ifs.is_open()) {
            std::streamsize sz = ifs.tellg();
            if (sz > 0) {
                ifs.seekg(0, std::ios::beg);
                std::vector<char> buf(static_cast<size_t>(sz));
                if (ifs.read(buf.data(), sz)) {
                    impl->engine.reset(impl->runtime->deserializeCudaEngine(buf.data(), buf.size()));
                    if (impl->engine) {
                        std::cout << "[cpp_trt_inferencer] Loaded cached engine: " << impl->engine_path << "\n";
                        return true;
                    }
                    std::cerr << "[cpp_trt_inferencer] Cached engine incompatible; rebuilding from ONNX...\n";
                }
            }
        }
    }

    // 2. Build from ONNX and cache
    std::vector<char> plan;
    if (!build_and_save_engine(impl, plan, out_err)) {
        return false;
    }

    impl->engine.reset(impl->runtime->deserializeCudaEngine(plan.data(), plan.size()));
    if (!impl->engine) {
        out_err = "deserializeCudaEngine failed after build";
        return false;
    }
    return true;
}

CoreStatus trt_get_info(CoreModule* self, CoreModuleInfo* out_info) {
    if (!self || !out_info) return CORE_ERR_INVALID_ARG;
    out_info->abi_major = CORE_SDK_ABI_MAJOR;
    out_info->abi_minor = CORE_SDK_ABI_MINOR;
    out_info->name = "cpp_trt_inferencer";
    out_info->version = "0.1.0";
    out_info->git_hash = "protoa-phase2-trt";
    return CORE_OK;
}

CoreStatus trt_init(CoreModule* self, const char* config_path) {
    auto* impl = as_impl(self);
    if (!impl) return CORE_ERR_INVALID_ARG;

    try {
        if (config_path && config_path[0] != '\0') {
            YAML::Node cfg = YAML::LoadFile(config_path);
            if (cfg["onnx_path"]) impl->onnx_path = cfg["onnx_path"].as<std::string>();
            if (cfg["engine_path"]) impl->engine_path = cfg["engine_path"].as<std::string>();
            if (cfg["fp16"]) impl->fp16 = cfg["fp16"].as<bool>();
            if (cfg["gpu_device_id"]) impl->gpu_device_id = cfg["gpu_device_id"].as<int>();
            if (cfg["conf_thres"]) impl->conf_thres = cfg["conf_thres"].as<float>();
            if (cfg["iou_thres"]) impl->iou_thres = cfg["iou_thres"].as<float>();
            if (cfg["enable_warmup"]) impl->enable_warmup = cfg["enable_warmup"].as<bool>();
            if (cfg["class_names"] && cfg["class_names"].IsMap()) {
                impl->class_names.clear();
                for (const auto& kv : cfg["class_names"]) {
                    impl->class_names[kv.first.as<int>()] = kv.second.as<std::string>();
                }
            }
        }

        cudaError_t ce = cudaSetDevice(impl->gpu_device_id);
        if (ce != cudaSuccess) {
            impl->set_estop(std::string("cudaSetDevice failed: ") + cudaGetErrorString(ce));
            return CORE_ERR_FATAL_ESTOP;
        }

        std::string err;
        if (!load_or_build_engine(impl, err)) {
            impl->set_estop(err);
            return CORE_ERR_CONFIG;
        }

        impl->context.reset(impl->engine->createExecutionContext());
        if (!impl->context) {
            impl->set_estop("createExecutionContext failed");
            return CORE_ERR_FATAL_ESTOP;
        }

        ce = cudaStreamCreate(&impl->stream);
        if (ce != cudaSuccess) {
            impl->set_estop(std::string("cudaStreamCreate failed: ") + cudaGetErrorString(ce));
            return CORE_ERR_FATAL_ESTOP;
        }

        // Inspect I/O tensors
        int nb = impl->engine->getNbIOTensors();
        for (int i = 0; i < nb; ++i) {
            const char* tname = impl->engine->getIOTensorName(i);
            auto mode = impl->engine->getTensorIOMode(tname);
            auto dims = impl->engine->getTensorShape(tname);
            if (mode == nvinfer1::TensorIOMode::kINPUT) {
                impl->input_name = tname;
                if (dims.nbDims == 4) {
                    impl->input_h = static_cast<int>(dims.d[2]);
                    impl->input_w = static_cast<int>(dims.d[3]);
                }
            } else {
                if (dims.nbDims == 3) {
                    impl->output0_name = tname;
                    impl->out0_channels = static_cast<int>(dims.d[1]);
                    impl->out0_anchors = static_cast<int>(dims.d[2]);
                } else if (dims.nbDims == 4) {
                    impl->output1_name = tname;
                    impl->num_masks = static_cast<int>(dims.d[1]);
                    impl->proto_h = static_cast<int>(dims.d[2]);
                    impl->proto_w = static_cast<int>(dims.d[3]);
                }
            }
        }

        if (impl->input_name.empty() || impl->output0_name.empty()) {
            impl->set_estop("TensorRT engine missing expected input/output tensors");
            return CORE_ERR_CONFIG;
        }

        impl->num_classes = impl->out0_channels - 4 - (impl->output1_name.empty() ? 0 : impl->num_masks);
        if (impl->num_classes <= 0) {
            impl->set_estop("Invalid YOLO11-seg output0 channel count");
            return CORE_ERR_CONFIG;
        }

        size_t in_elems = static_cast<size_t>(3) * impl->input_h * impl->input_w;
        size_t out0_elems = static_cast<size_t>(impl->out0_channels) * impl->out0_anchors;
        size_t out1_elems = impl->output1_name.empty()
                                ? 0
                                : static_cast<size_t>(impl->num_masks) * impl->proto_h * impl->proto_w;

        impl->h_input.assign(in_elems, 0.0f);
        impl->h_output0.assign(out0_elems, 0.0f);
        if (out1_elems > 0) impl->h_output1.assign(out1_elems, 0.0f);

        if (cudaMalloc(&impl->d_input, in_elems * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&impl->d_output0, out0_elems * sizeof(float)) != cudaSuccess ||
            (out1_elems > 0 && cudaMalloc(&impl->d_output1, out1_elems * sizeof(float)) != cudaSuccess)) {
            impl->set_estop("cudaMalloc failed for TensorRT I/O buffers");
            return CORE_ERR_FATAL_ESTOP;
        }

        impl->context->setTensorAddress(impl->input_name.c_str(), impl->d_input);
        impl->context->setTensorAddress(impl->output0_name.c_str(), impl->d_output0);
        if (out1_elems > 0) {
            impl->context->setTensorAddress(impl->output1_name.c_str(), impl->d_output1);
        }

        if (impl->enable_warmup) {
            auto tw0 = std::chrono::steady_clock::now();
            for (int w = 0; w < 2; ++w) {
                cudaMemcpyAsync(impl->d_input, impl->h_input.data(), in_elems * sizeof(float),
                                cudaMemcpyHostToDevice, impl->stream);
                if (!impl->context->enqueueV3(impl->stream)) {
                    impl->set_estop("TensorRT warmup enqueueV3 failed");
                    return CORE_ERR_FATAL_ESTOP;
                }
                cudaStreamSynchronize(impl->stream);
            }
            double wms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tw0).count();
            std::cout << "[cpp_trt_inferencer] Ready active_provider=TensorRT_CPP input=("
                      << impl->input_w << "x" << impl->input_h << ") classes=" << impl->num_classes
                      << " warmup_ms=" << std::fixed << std::setprecision(2) << wms << "\n";
        }

        impl->last_heartbeat_ns.store(now_ns());
        impl->state.store(CORE_STATE_INITIALIZED);
        return CORE_OK;
    } catch (const YAML::Exception& ex) {
        impl->set_estop(std::string("YAML error: ") + ex.what());
        return CORE_ERR_CONFIG;
    } catch (const std::exception& ex) {
        impl->set_estop(std::string("init exception: ") + ex.what());
        return CORE_ERR_FATAL_ESTOP;
    } catch (...) {
        impl->set_estop("Unknown exception in trt_init");
        return CORE_ERR_FATAL_ESTOP;
    }
}

CoreStatus trt_set_output_cb(CoreModule* self, CoreOutputCallback cb, void* bus_ctx) {
    auto* impl = as_impl(self);
    if (!impl) return CORE_ERR_INVALID_ARG;
    impl->output_cb = cb;
    impl->bus_ctx = bus_ctx;
    return CORE_OK;
}

CoreStatus trt_start(CoreModule* self) {
    auto* impl = as_impl(self);
    if (!impl) return CORE_ERR_INVALID_ARG;
    impl->last_heartbeat_ns.store(now_ns());
    impl->state.store(CORE_STATE_RUNNING);
    return CORE_OK;
}

CoreStatus trt_push_input(CoreModule* self, const CorePacket* packet) {
    auto* impl = as_impl(self);
    if (!impl || !packet || !packet->data_ptr || packet->data_size == 0) {
        if (impl) impl->error_count.fetch_add(1);
        return CORE_ERR_INVALID_ARG;
    }
    if (impl->state.load() != CORE_STATE_RUNNING) {
        return CORE_ERR_FATAL_ESTOP;
    }

    try {
        std::lock_guard<std::mutex> lock(impl->infer_mutex);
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

        const auto* src_rgb = static_cast<const uint8_t*>(packet->data_ptr);
        float ratio = 1.0f, dw = 0.0f, dh = 0.0f;
        letterbox_rgb_to_nchw(src_rgb, width, height, channels,
                              impl->input_w, impl->input_h, impl->h_input.data(),
                              ratio, dw, dh);

        size_t in_bytes = impl->h_input.size() * sizeof(float);
        size_t out0_bytes = impl->h_output0.size() * sizeof(float);
        size_t out1_bytes = impl->h_output1.size() * sizeof(float);

        if (cudaMemcpyAsync(impl->d_input, impl->h_input.data(), in_bytes,
                            cudaMemcpyHostToDevice, impl->stream) != cudaSuccess ||
            !impl->context->enqueueV3(impl->stream) ||
            cudaMemcpyAsync(impl->h_output0.data(), impl->d_output0, out0_bytes,
                            cudaMemcpyDeviceToHost, impl->stream) != cudaSuccess ||
            (out1_bytes > 0 && cudaMemcpyAsync(impl->h_output1.data(), impl->d_output1, out1_bytes,
                                               cudaMemcpyDeviceToHost, impl->stream) != cudaSuccess) ||
            cudaStreamSynchronize(impl->stream) != cudaSuccess) {
            impl->set_estop("CUDA/TensorRT inference execution failed");
            return CORE_ERR_FATAL_ESTOP;
        }

        // Decode YOLO11-seg output0: [out0_channels, out0_anchors]
        const int N = impl->out0_anchors;
        const int nc = impl->num_classes;
        const int nm = impl->output1_name.empty() ? 0 : impl->num_masks;
        const float* out0 = impl->h_output0.data();

        std::vector<DetectionCand> cands;
        cands.reserve(64);
        for (int a = 0; a < N; ++a) {
            float best_score = 0.0f;
            int best_cls = 0;
            for (int c = 0; c < nc; ++c) {
                float s = out0[(4 + c) * N + a];
                if (s > best_score) {
                    best_score = s;
                    best_cls = c;
                }
            }
            if (best_score < impl->conf_thres) continue;

            float cx = (out0[0 * N + a] - dw) / ratio;
            float cy = (out0[1 * N + a] - dh) / ratio;
            float bw = out0[2 * N + a] / ratio;
            float bh = out0[3 * N + a] / ratio;

            float x1 = (std::max)(0.0f, (std::min)(static_cast<float>(width - 1), cx - bw * 0.5f));
            float y1 = (std::max)(0.0f, (std::min)(static_cast<float>(height - 1), cy - bh * 0.5f));
            float x2 = (std::max)(0.0f, (std::min)(static_cast<float>(width), cx + bw * 0.5f));
            float y2 = (std::max)(0.0f, (std::min)(static_cast<float>(height), cy + bh * 0.5f));

            cands.push_back({x1, y1, x2, y2, best_score, best_cls, a});
        }

        std::sort(cands.begin(), cands.end(),
                  [](const DetectionCand& a, const DetectionCand& b) { return a.score > b.score; });

        std::vector<DetectionCand> kept;
        std::vector<bool> suppressed(cands.size(), false);
        for (size_t i = 0; i < cands.size(); ++i) {
            if (suppressed[i]) continue;
            kept.push_back(cands[i]);
            for (size_t j = i + 1; j < cands.size(); ++j) {
                if (!suppressed[j] && compute_iou(cands[i], cands[j]) > impl->iou_thres) {
                    suppressed[j] = true;
                }
            }
        }

        // Decode masks & polygons for kept detections in proto space (fast!)
        std::vector<DetectionOut> dets;
        dets.reserve(kept.size());
        const float* protos = impl->h_output1.data();
        const int mh = impl->proto_h;
        const int mw = impl->proto_w;
        const size_t proto_plane = static_cast<size_t>(mh) * mw;
        const float proto_sx = static_cast<float>(mw) / impl->input_w;
        const float proto_sy = static_cast<float>(mh) / impl->input_h;

        for (const auto& c : kept) {
            DetectionOut d;
            d.class_id = c.class_id;
            auto it_name = impl->class_names.find(c.class_id);
            d.label = (it_name != impl->class_names.end()) ? it_name->second
                                                           : ("class_" + std::to_string(c.class_id));
            d.score = c.score;
            d.bx = static_cast<int>(std::round(c.x1));
            d.by = static_cast<int>(std::round(c.y1));
            d.bw = (std::max)(1, static_cast<int>(std::round(c.x2 - c.x1)));
            d.bh = (std::max)(1, static_cast<int>(std::round(c.y2 - c.y1)));

            if (nm > 0 && !impl->h_output1.empty()) {
                float coeffs[64];
                int n_use = (std::min)(nm, 64);
                for (int m = 0; m < n_use; ++m) {
                    coeffs[m] = out0[(4 + nc + m) * N + c.anchor_idx];
                }

                // Map original bbox to proto coordinates
                int px0 = (std::max)(0, static_cast<int>(std::floor((c.x1 * ratio + dw) * proto_sx)));
                int py0 = (std::max)(0, static_cast<int>(std::floor((c.y1 * ratio + dh) * proto_sy)));
                int px1 = (std::min)(mw - 1, static_cast<int>(std::ceil((c.x2 * ratio + dw) * proto_sx)));
                int py1 = (std::min)(mh - 1, static_cast<int>(std::ceil((c.y2 * ratio + dh) * proto_sy)));

                std::vector<std::pair<int, int>> mask_pts;
                for (int py = py0; py <= py1; ++py) {
                    int row_min_x = mw, row_max_x = -1;
                    for (int px = px0; px <= px1; ++px) {
                        float acc = 0.0f;
                        size_t off = static_cast<size_t>(py) * mw + px;
                        for (int m = 0; m < n_use; ++m) {
                            acc += coeffs[m] * protos[m * proto_plane + off];
                        }
                        if (acc > 0.0f) { // sigmoid(acc) > 0.5 <=> acc > 0
                            if (px < row_min_x) row_min_x = px;
                            if (px > row_max_x) row_max_x = px;
                        }
                    }
                    if (row_max_x >= row_min_x) {
                        int oy = static_cast<int>(std::round(((py + 0.5f) / proto_sy - dh) / ratio));
                        int ox0 = static_cast<int>(std::round(((row_min_x + 0.5f) / proto_sx - dw) / ratio));
                        int ox1 = static_cast<int>(std::round(((row_max_x + 0.5f) / proto_sx - dw) / ratio));
                        oy = (std::max)(d.by, (std::min)(d.by + d.bh - 1, oy));
                        ox0 = (std::max)(d.bx, (std::min)(d.bx + d.bw - 1, ox0));
                        ox1 = (std::max)(d.bx, (std::min)(d.bx + d.bw - 1, ox1));
                        mask_pts.emplace_back(ox0, oy);
                        if (ox1 != ox0) mask_pts.emplace_back(ox1, oy);
                    }
                }
                if (mask_pts.size() >= 3) {
                    d.polygon = compute_convex_hull(mask_pts);
                }
            }

            if (d.polygon.size() < 3) {
                d.polygon = {
                    {d.bx, d.by},
                    {d.bx + d.bw, d.by},
                    {d.bx + d.bw, d.by + d.bh},
                    {d.bx, d.by + d.bh},
                };
            }
            dets.push_back(std::move(d));
        }

        double infer_ms = std::chrono::duration<double, std::milli>(
                              std::chrono::steady_clock::now() - t0)
                              .count();
        impl->total_frames += 1;
        impl->total_infer_ms += infer_ms;
        impl->avg_takt_ms.store(impl->total_infer_ms / static_cast<double>(impl->total_frames));
        impl->last_heartbeat_ns.store(now_ns());
        std::cout << "[cpp_trt_inferencer] frame=" << impl->total_frames
                  << " file=" << filename
                  << " infer_ms=" << std::fixed << std::setprecision(3) << infer_ms
                  << " dets=" << dets.size() << "\n";

        // Copy original RGB untouched into OwnedTrtPacket
        auto* owned = new OwnedTrtPacket();
        owned->type = packet->type ? packet->type : "image_rgb";
        owned->pixels.assign(src_rgb, src_rgb + packet->data_size);

        std::ostringstream oss;
        oss << "{\"filename\":\"" << filename << "\""
            << ",\"width\":" << width
            << ",\"height\":" << height
            << ",\"channels\":" << channels
            << ",\"engine\":\"tensorrt_cpp_yolo11_seg\""
            << ",\"active_provider\":\"TensorRT_CPP\""
            << ",\"infer_ms\":" << std::fixed << std::setprecision(3) << infer_ms
            << ",\"detections\":[";
        for (size_t i = 0; i < dets.size(); ++i) {
            const auto& d = dets[i];
            if (i > 0) oss << ",";
            oss << "{\"class_id\":" << d.class_id
                << ",\"class\":\"" << d.label << "\""
                << ",\"score\":" << std::fixed << std::setprecision(4) << d.score
                << ",\"bbox\":[" << d.bx << "," << d.by << "," << d.bw << "," << d.bh << "]"
                << ",\"polygon\":[";
            for (size_t p = 0; p < d.polygon.size(); ++p) {
                if (p > 0) oss << ",";
                oss << "[" << d.polygon[p].first << "," << d.polygon[p].second << "]";
            }
            oss << "]}";
        }
        oss << "]}";
        owned->meta_json = oss.str();

        if (impl->output_cb) {
            CorePacket out_pkt{};
            out_pkt.packet_id = packet->packet_id;
            out_pkt.timestamp_ns = now_ns();
            out_pkt.type = owned->type.c_str();
            out_pkt.data_ptr = owned->pixels.data();
            out_pkt.data_size = owned->pixels.size();
            out_pkt.meta_json = owned->meta_json.c_str();
            out_pkt.owner_ctx = owned;
            out_pkt.release_fn = &release_trt_packet;
            return impl->output_cb(impl->bus_ctx, &out_pkt);
        }

        delete owned;
        return CORE_OK;
    } catch (const std::exception& ex) {
        impl->set_estop(std::string("push_input exception: ") + ex.what());
        return CORE_ERR_FATAL_ESTOP;
    } catch (...) {
        impl->set_estop("Unknown exception in trt_push_input");
        return CORE_ERR_FATAL_ESTOP;
    }
}

CoreStatus trt_get_health(CoreModule* self, CoreHealth* out_health) {
    auto* impl = as_impl(self);
    if (!impl || !out_health) return CORE_ERR_INVALID_ARG;
    std::memset(out_health, 0, sizeof(CoreHealth));
    out_health->state = impl->state.load();
    out_health->last_heartbeat_ns = impl->last_heartbeat_ns.load();
    out_health->avg_takt_ms = impl->avg_takt_ms.load();
    out_health->error_count = impl->error_count.load();
    out_health->last_error = impl->last_error.load();

    {
        std::lock_guard<std::mutex> lock(impl->err_msg_mutex);
        if (!impl->last_error_msg.empty()) {
            std::snprintf(out_health->last_error_msg, sizeof(out_health->last_error_msg),
                          "%s", impl->last_error_msg.c_str());
        }
    }

    if (out_health->state == CORE_STATE_ESTOP || out_health->last_error == CORE_ERR_FATAL_ESTOP) {
        return CORE_ERR_FATAL_ESTOP;
    }
    return CORE_OK;
}

CoreStatus trt_stop(CoreModule* self) {
    auto* impl = as_impl(self);
    if (!impl) return CORE_ERR_INVALID_ARG;
    std::lock_guard<std::mutex> lock(impl->infer_mutex);
    if (impl->stream) {
        cudaStreamSynchronize(impl->stream);
    }
    if (impl->total_frames > 0) {
        std::cout << "[cpp_trt_inferencer] Summary: frames=" << impl->total_frames
                  << " avg_infer_ms=" << std::fixed << std::setprecision(3)
                  << (impl->total_infer_ms / static_cast<double>(impl->total_frames))
                  << " total_infer_ms=" << impl->total_infer_ms << "\n";
    }
    if (impl->state.load() != CORE_STATE_ESTOP) {
        impl->state.store(CORE_STATE_STOPPED);
    }
    return CORE_OK;
}

void trt_destroy(CoreModule* self) {
    auto* impl = as_impl(self);
    if (!impl) return;
    trt_stop(self);
    delete impl;
}

} // namespace

extern "C" CORE_SDK_EXPORT CoreStatus core_create_module(CoreModule** out_module) {
    if (!out_module) return CORE_ERR_INVALID_ARG;
    auto* impl = new CppTrtInferencerImpl();
    impl->vtable.get_info = &trt_get_info;
    impl->vtable.init = &trt_init;
    impl->vtable.set_output_cb = &trt_set_output_cb;
    impl->vtable.start = &trt_start;
    impl->vtable.push_input = &trt_push_input;
    impl->vtable.get_health = &trt_get_health;
    impl->vtable.stop = &trt_stop;
    impl->vtable.destroy = &trt_destroy;
    impl->vtable.impl = impl;

    *out_module = &impl->vtable;
    return CORE_OK;
}
