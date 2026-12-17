#include "core_bootstrap.h"
#include "core_sdk_abi.h"
#include "pipeline_bus.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

#if defined(_WIN32) || defined(_WIN64)
  #ifndef WIN32_LEAN_AND_MEAN
    #define WIN32_LEAN_AND_MEAN
  #endif
  #include <windows.h>
#else
  #include <signal.h>
#endif

namespace fs = std::filesystem;

namespace {

int find_log_index(const std::vector<std::string>& log, const std::string& substr) {
    for (size_t i = 0; i < log.size(); ++i) {
        if (log[i].find(substr) != std::string::npos) {
            return static_cast<int>(i);
        }
    }
    return -1;
}

size_t count_input_images(const fs::path& dir) {
    size_t count = 0;
    if (fs::exists(dir) && fs::is_directory(dir)) {
        for (const auto& entry : fs::directory_iterator(dir)) {
            if (entry.is_regular_file()) {
                auto ext = entry.path().extension().string();
                std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
                if (ext == ".png" || ext == ".jpg" || ext == ".jpeg") {
                    ++count;
                }
            }
        }
    }
    return count;
}

struct TestTempFile {
    fs::path path;
    explicit TestTempFile(const std::string& name, const std::string& content) {
        path = fs::temp_directory_path() / name;
        std::ofstream ofs(path, std::ios::trunc);
        ofs << content;
    }
    ~TestTempFile() {
        std::error_code ec;
        fs::remove(path, ec);
    }
};

struct LeakTracker {
    std::atomic<int> allocs{0};
    std::atomic<int> releases{0};
};

void test_release_fn(void* owner_ctx, const CorePacket* /*pkt*/) {
    auto* tracker = static_cast<LeakTracker*>(owner_ctx);
    tracker->releases.fetch_add(1);
}

CoreStatus noop_get_info(CoreModule*, CoreModuleInfo*) { return CORE_OK; }
CoreStatus noop_init(CoreModule*, const char*) { return CORE_OK; }
CoreStatus noop_set_output_cb(CoreModule*, CoreOutputCallback, void*) { return CORE_OK; }
CoreStatus noop_start(CoreModule*) { return CORE_OK; }
CoreStatus noop_get_health(CoreModule*, CoreHealth*) { return CORE_OK; }
CoreStatus noop_stop(CoreModule*) { return CORE_OK; }
void noop_destroy(CoreModule*) {}

struct CountingTarget {
    CoreModule vtable{};
    std::atomic<int> received{0};
    uint32_t delay_ms = 0;
};

CoreStatus counting_push_input(CoreModule* self, const CorePacket* /*pkt*/) {
    auto* target = static_cast<CountingTarget*>(self->impl);
    if (target->delay_ms > 0) {
        std::this_thread::sleep_for(std::chrono::milliseconds(target->delay_ms));
    }
    target->received.fetch_add(1);
    return CORE_OK;
}

CoreModule make_counting_module(CountingTarget& target) {
    CoreModule m{};
    m.get_info = &noop_get_info;
    m.init = &noop_init;
    m.set_output_cb = &noop_set_output_cb;
    m.start = &noop_start;
    m.push_input = &counting_push_input;
    m.get_health = &noop_get_health;
    m.stop = &noop_stop;
    m.destroy = &noop_destroy;
    m.impl = &target;
    return m;
}

} // namespace

// [Pass 1] --manifest manifests/product_manifest.yaml --profile sil
TEST(ContractTest, Pass1_SilPipelineEndToEnd) {
    fs::path manifest = fs::path(PROTOA_SOURCE_DIR) / "manifests" / "product_manifest.yaml";
    protoa::CoreBootstrap bootstrap;
    protoa::BootstrapReport report = bootstrap.run(manifest.string(), "sil", 3000);

    EXPECT_EQ(report.final_status, CORE_OK) << report.error_message;
    EXPECT_FALSE(report.abi_mismatch_blocked);
    EXPECT_FALSE(report.watchdog_triggered_estop);
    EXPECT_EQ(report.total_packets_pushed, 10u);
    EXPECT_EQ(report.total_packets_delivered, 10u);
    EXPECT_EQ(report.total_packets_dropped, 0u);

    int sink_start = find_log_index(report.lifecycle_log, "Started sink/processor: sink");
    int src_start = find_log_index(report.lifecycle_log, "Started source: source");
    int src_stop = find_log_index(report.lifecycle_log, "Stopped source: source");
    int sink_stop = find_log_index(report.lifecycle_log, "Stopped sink/processor: sink");

    ASSERT_GE(sink_start, 0);
    ASSERT_GE(src_start, 0);
    ASSERT_GE(src_stop, 0);
    ASSERT_GE(sink_stop, 0);

    EXPECT_LT(sink_start, src_start) << "Sink must start before Source";
    EXPECT_LT(src_stop, sink_stop) << "Source must stop before Sink";
}

// [Pass 2] bad_abi_dummy.dll load blocked due to ABI Major=2 mismatch
TEST(ContractTest, Pass2_BadAbiDummyBlockedBeforeStart) {
    TestTempFile bad_manifest("protoa_bad_abi_manifest.yaml", R"(
product: ProtoA
version: "0.1.0"
active_profile: sil
modules:
  - id: bad_mod
    role: processor
    dll_by_profile:
      sil: bad_abi_dummy.dll
pipeline_graph: []
)");

    protoa::CoreBootstrap bootstrap;
    protoa::BootstrapReport report = bootstrap.run(bad_manifest.path.string(), "sil");

    EXPECT_EQ(report.final_status, CORE_ERR_ABI_MISMATCH);
    EXPECT_TRUE(report.abi_mismatch_blocked);
    EXPECT_EQ(find_log_index(report.lifecycle_log, "Started"), -1)
        << "No module should be started when ABI verification fails";
}

// [Pass 3] dummy_sink returns CORE_ERR_FATAL_ESTOP -> Watchdog detects & Safe Stops within 500ms
TEST(ContractTest, Pass3_WatchdogDetectsEstopWithin500ms) {
    fs::path src_cfg = fs::path(PROTOA_SOURCE_DIR) / "configs" / "dummy_source.yaml";
    TestTempFile estop_sink_cfg("protoa_estop_sink.yaml", R"(
simulate_estop: true
estop_after_packets: 3
verify_payload: true
)");

    std::string manifest_yaml =
        "product: ProtoA\n"
        "version: \"0.1.0\"\n"
        "active_profile: sil\n"
        "watchdog:\n"
        "  poll_interval_ms: 50\n"
        "  stop_timeout_ms: 500\n"
        "modules:\n"
        "  - id: source\n"
        "    role: source\n"
        "    config: \"" + src_cfg.generic_string() + "\"\n"
        "    dll_by_profile:\n"
        "      sil: dummy_source.dll\n"
        "  - id: sink\n"
        "    role: sink\n"
        "    config: \"" + estop_sink_cfg.path.generic_string() + "\"\n"
        "    dll_by_profile:\n"
        "      sil: dummy_sink.dll\n"
        "pipeline_graph:\n"
        "  - from: source\n"
        "    to: sink\n"
        "    queue_capacity: 16\n"
        "    overflow_policy: drop_oldest\n";

    TestTempFile estop_manifest("protoa_estop_manifest.yaml", manifest_yaml);

    protoa::CoreBootstrap bootstrap;
    protoa::BootstrapReport report = bootstrap.run(estop_manifest.path.string(), "sil", 5000);

    EXPECT_TRUE(report.watchdog_triggered_estop);
    EXPECT_EQ(report.final_status, CORE_ERR_FATAL_ESTOP);
    EXPECT_LT(report.watchdog_reaction_ms, 500u);

    int src_stop = find_log_index(report.lifecycle_log, "Stopped source: source");
    int sink_stop = find_log_index(report.lifecycle_log, "Stopped sink/processor: sink");
    ASSERT_GE(src_stop, 0);
    ASSERT_GE(sink_stop, 0);
    EXPECT_LT(src_stop, sink_stop);
}

TEST(PipelineBusTest, DropOldestReleasesAllPackets) {
    CountingTarget target;
    target.delay_ms = 20;
    CoreModule mod = make_counting_module(target);
    target.vtable = mod;

    protoa::PipelineBus bus("src", "sink", 2, protoa::OverflowPolicy::DropOldest, &target.vtable);
    bus.start();

    LeakTracker tracker;
    for (int i = 0; i < 6; ++i) {
        tracker.allocs.fetch_add(1);
        CorePacket pkt{};
        pkt.packet_id = static_cast<uint64_t>(i + 1);
        pkt.owner_ctx = &tracker;
        pkt.release_fn = &test_release_fn;
        EXPECT_EQ(bus.push(&pkt), CORE_OK);
    }

    bus.stop_and_drain();
    EXPECT_EQ(tracker.releases.load(), tracker.allocs.load());
    EXPECT_EQ(bus.delivered_count() + bus.dropped_count(), 6u);
}

TEST(PipelineBusTest, BlockPolicyDeliversAllWithoutDrops) {
    CountingTarget target;
    target.delay_ms = 5;
    CoreModule mod = make_counting_module(target);
    target.vtable = mod;

    protoa::PipelineBus bus("src", "sink", 2, protoa::OverflowPolicy::Block, &target.vtable);
    bus.start();

    LeakTracker tracker;
    for (int i = 0; i < 6; ++i) {
        tracker.allocs.fetch_add(1);
        CorePacket pkt{};
        pkt.packet_id = static_cast<uint64_t>(i + 1);
        pkt.owner_ctx = &tracker;
        pkt.release_fn = &test_release_fn;
        EXPECT_EQ(bus.push(&pkt), CORE_OK);
    }

    bus.stop_and_drain();
    EXPECT_EQ(bus.dropped_count(), 0u);
    EXPECT_EQ(bus.delivered_count(), 6u);
    EXPECT_EQ(tracker.releases.load(), tracker.allocs.load());
}

// Phase 2-1: 3-stage image pipeline (image_replay -> simple_inspector -> result_saver)
TEST(ContractTest, Phase2_ImagePipelineEndToEnd) {
    fs::path root = fs::path(PROTOA_SOURCE_DIR);
    fs::path out_dir = root / "output" / "images";
    fs::path csv_file = root / "output" / "results.csv";

    std::error_code ec;
    fs::remove_all(out_dir, ec);
    fs::remove(csv_file, ec);

    const size_t n_imgs = count_input_images(root / "data" / "input_images");
    ASSERT_GE(n_imgs, 5u);

    fs::path manifest = root / "manifests" / "image_pipeline_manifest.yaml";
    protoa::CoreBootstrap bootstrap;
    protoa::BootstrapReport report = bootstrap.run(manifest.string(), "sil", 5000);

    EXPECT_EQ(report.final_status, CORE_OK) << report.error_message;
    // 2 edges x n_imgs images
    EXPECT_EQ(report.total_packets_pushed, n_imgs * 2);
    EXPECT_EQ(report.total_packets_delivered, n_imgs * 2);
    EXPECT_EQ(report.total_packets_dropped, 0u);

    for (int i = 1; i <= 5; ++i) {
        fs::path img_path = out_dir / ("proc_sample_0" + std::to_string(i) + ".png");
        EXPECT_TRUE(fs::exists(img_path)) << "Missing output image: " << img_path;
        EXPECT_GT(fs::file_size(img_path), 0u);
    }

    ASSERT_TRUE(fs::exists(csv_file));
    std::ifstream ifs(csv_file);
    std::vector<std::string> lines;
    std::string line;
    while (std::getline(ifs, line)) {
        if (!line.empty()) {
            lines.push_back(line);
        }
    }
    // 1 header + n_imgs data rows
    ASSERT_EQ(lines.size(), n_imgs + 1);
    EXPECT_EQ(lines[0], "packet_id,filename,width,height,bbox_x,bbox_y,bbox_w,bbox_h,process_ms");
}

// Phase 2-2: C++ (image_replay) -> Python (python_proxy + py_inspector) -> C++ (result_saver)
TEST(ContractTest, Hybrid_EndToEnd) {
    fs::path root = fs::path(PROTOA_SOURCE_DIR);
    fs::path out_dir = root / "output" / "hybrid_images";
    fs::path csv_file = root / "output" / "hybrid_results.csv";

    std::error_code ec;
    fs::remove_all(out_dir, ec);
    fs::remove(csv_file, ec);

    const size_t n_imgs = count_input_images(root / "data" / "input_images");
    ASSERT_GE(n_imgs, 5u);

    fs::path manifest = root / "manifests" / "hybrid_pipeline_manifest.yaml";
    protoa::CoreBootstrap bootstrap;
    protoa::BootstrapReport report = bootstrap.run(manifest.string(), "sil", 10000);

    EXPECT_EQ(report.final_status, CORE_OK) << report.error_message;
    EXPECT_EQ(report.total_packets_pushed, n_imgs * 2);
    EXPECT_EQ(report.total_packets_delivered, n_imgs * 2);
    EXPECT_EQ(report.total_packets_dropped, 0u);

    for (int i = 1; i <= 5; ++i) {
        fs::path img_path = out_dir / ("proc_sample_0" + std::to_string(i) + ".png");
        EXPECT_TRUE(fs::exists(img_path)) << "Missing hybrid output image: " << img_path;
        EXPECT_GT(fs::file_size(img_path), 0u);
    }

    ASSERT_TRUE(fs::exists(csv_file));
    std::ifstream ifs(csv_file);
    std::vector<std::string> lines;
    std::string line;
    while (std::getline(ifs, line)) {
        if (!line.empty()) {
            lines.push_back(line);
        }
    }
    ASSERT_EQ(lines.size(), n_imgs + 1);
    EXPECT_EQ(lines[0], "packet_id,filename,width,height,bbox_x,bbox_y,bbox_w,bbox_h,process_ms");
}

// Phase 2-2: Killing Python subprocess triggers Watchdog E-Stop within 500ms
TEST(ContractTest, Hybrid_PythonCrashTriggersEstop) {
    fs::path root = fs::path(PROTOA_SOURCE_DIR);
    fs::path pid_path = fs::temp_directory_path() / "protoa_py_crash.pid";
    std::error_code ec;
    fs::remove(pid_path, ec);

    TestTempFile src_cfg("protoa_crash_src.yaml",
                         "input_dir: \"" + (root / "data" / "input_images").generic_string() + "\"\n"
                         "interval_ms: 200\n");

    TestTempFile proxy_cfg("protoa_crash_proxy.yaml",
                           "python_exe: \"python\"\n"
                           "worker_script: \"" + (root / "py_sdk" / "worker_host.py").generic_string() + "\"\n"
                           "module_path: \"" + (root / "py_modules" / "py_inspector" / "inspector.py").generic_string() + "\"\n"
                           "module_config: \"\"\n"
                           "pid_file: \"" + pid_path.generic_string() + "\"\n"
                           "startup_timeout_ms: 5000\n");

    TestTempFile saver_cfg("protoa_crash_saver.yaml",
                           "output_dir: \"" + (fs::temp_directory_path() / "protoa_crash_imgs").generic_string() + "\"\n"
                           "csv_path: \"" + (fs::temp_directory_path() / "protoa_crash.csv").generic_string() + "\"\n");

    std::string manifest_yaml =
        "product: ProtoA\n"
        "version: \"0.1.0\"\n"
        "active_profile: sil\n"
        "watchdog:\n"
        "  poll_interval_ms: 50\n"
        "  stop_timeout_ms: 500\n"
        "modules:\n"
        "  - id: replay\n"
        "    role: source\n"
        "    config: \"" + src_cfg.path.generic_string() + "\"\n"
        "    dll_by_profile:\n"
        "      sil: image_replay.dll\n"
        "  - id: inspector\n"
        "    role: processor\n"
        "    config: \"" + proxy_cfg.path.generic_string() + "\"\n"
        "    dll_by_profile:\n"
        "      sil: python_proxy.dll\n"
        "  - id: saver\n"
        "    role: sink\n"
        "    config: \"" + saver_cfg.path.generic_string() + "\"\n"
        "    dll_by_profile:\n"
        "      sil: result_saver.dll\n"
        "pipeline_graph:\n"
        "  - from: replay\n"
        "    to: inspector\n"
        "    queue_capacity: 8\n"
        "    overflow_policy: block\n"
        "  - from: inspector\n"
        "    to: saver\n"
        "    queue_capacity: 8\n"
        "    overflow_policy: block\n";

    TestTempFile crash_manifest("protoa_crash_manifest.yaml", manifest_yaml);

    protoa::CoreBootstrap bootstrap;
    protoa::BootstrapReport report;
    std::thread runner([&]() {
        report = bootstrap.run(crash_manifest.path.string(), "sil", 8000);
    });

    // Wait for Python PID file to be written
    unsigned long py_pid = 0;
    for (int i = 0; i < 60; ++i) {
        if (fs::exists(pid_path)) {
            std::ifstream pfs(pid_path);
            if (pfs >> py_pid && py_pid > 0) {
                break;
            }
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    ASSERT_GT(py_pid, 0ul) << "Python worker PID was not recorded";

    // Give pipeline enough time to finish startup and enter Stage 4 monitoring, then force-kill Python subprocess
    std::this_thread::sleep_for(std::chrono::milliseconds(500));
#if defined(_WIN32) || defined(_WIN64)
    HANDLE hProc = OpenProcess(PROCESS_TERMINATE, FALSE, static_cast<DWORD>(py_pid));
    ASSERT_NE(hProc, nullptr);
    EXPECT_TRUE(TerminateProcess(hProc, 1));
    CloseHandle(hProc);
#else
    kill(static_cast<pid_t>(py_pid), SIGKILL);
#endif

    runner.join();
    fs::remove(pid_path, ec);

    EXPECT_TRUE(report.watchdog_triggered_estop);
    EXPECT_EQ(report.final_status, CORE_ERR_FATAL_ESTOP);
    EXPECT_LT(report.watchdog_reaction_ms, 500u);
}

// Phase 2-1 v2: simple_inspector_v2.dll (red bbox + center crosshair, backward-compatible ABI v1.0)
TEST(ContractTest, Phase2_ImagePipelineV2EndToEnd) {
    fs::path root = fs::path(PROTOA_SOURCE_DIR);
    fs::path out_dir = root / "output" / "v2_images";
    fs::path csv_file = root / "output" / "v2_results.csv";

    std::error_code ec;
    fs::remove_all(out_dir, ec);
    fs::remove(csv_file, ec);

    const size_t n_imgs = count_input_images(root / "data" / "input_images");
    ASSERT_GE(n_imgs, 5u);

    fs::path manifest = root / "manifests" / "image_pipeline_v2_manifest.yaml";
    protoa::CoreBootstrap bootstrap;
    protoa::BootstrapReport report = bootstrap.run(manifest.string(), "sil", 5000);

    EXPECT_EQ(report.final_status, CORE_OK) << report.error_message;
    EXPECT_EQ(report.total_packets_pushed, n_imgs * 2);
    EXPECT_EQ(report.total_packets_delivered, n_imgs * 2);
    EXPECT_EQ(report.total_packets_dropped, 0u);

    for (int i = 1; i <= 5; ++i) {
        fs::path img_path = out_dir / ("proc_sample_0" + std::to_string(i) + ".png");
        EXPECT_TRUE(fs::exists(img_path)) << "Missing v2 output image: " << img_path;
        EXPECT_GT(fs::file_size(img_path), 0u);
    }

    ASSERT_TRUE(fs::exists(csv_file));
    std::ifstream ifs(csv_file);
    std::vector<std::string> lines;
    std::string line;
    while (std::getline(ifs, line)) {
        if (!line.empty()) {
            lines.push_back(line);
        }
    }
    ASSERT_EQ(lines.size(), n_imgs + 1);
    EXPECT_EQ(lines[0], "packet_id,filename,width,height,bbox_x,bbox_y,bbox_w,bbox_h,process_ms");
}

// 4-stage pipeline: image_replay -> py_inferencer (python_proxy) -> cpp_visualizer -> result_saver
TEST(ContractTest, InferViz_4StageEndToEnd) {
    fs::path root = fs::path(PROTOA_SOURCE_DIR);
    fs::path out_dir = root / "output" / "infer_images";
    fs::path csv_file = root / "output" / "infer_results.csv";

    std::error_code ec;
    fs::remove_all(out_dir, ec);
    fs::remove(csv_file, ec);

    const size_t n_imgs = count_input_images(root / "data" / "input_images");
    ASSERT_GE(n_imgs, 5u);

    fs::path manifest = root / "manifests" / "infer_viz_manifest.yaml";
    protoa::CoreBootstrap bootstrap;
    protoa::BootstrapReport report = bootstrap.run(manifest.string(), "sil", 15000);

    EXPECT_EQ(report.final_status, CORE_OK) << report.error_message;
    // 3 edges x n_imgs images
    EXPECT_EQ(report.total_packets_pushed, n_imgs * 3);
    EXPECT_EQ(report.total_packets_delivered, n_imgs * 3);
    EXPECT_EQ(report.total_packets_dropped, 0u);

    for (int i = 1; i <= 5; ++i) {
        fs::path img_path = out_dir / ("proc_sample_0" + std::to_string(i) + ".png");
        EXPECT_TRUE(fs::exists(img_path)) << "Missing infer_viz output image: " << img_path;
        EXPECT_GT(fs::file_size(img_path), 0u);
    }

    ASSERT_TRUE(fs::exists(csv_file));
    std::ifstream ifs(csv_file);
    std::vector<std::string> lines;
    std::string line;
    while (std::getline(ifs, line)) {
        if (!line.empty()) {
            lines.push_back(line);
        }
    }
    ASSERT_EQ(lines.size(), n_imgs + 1);
    EXPECT_EQ(lines[0], "packet_id,filename,width,height,bbox_x,bbox_y,bbox_w,bbox_h,process_ms");
}

#ifdef PROTOA_HAS_TRT
// Phase 2 GPU Optimization: C++ TensorRT DLL ABI check + 4-stage E2E pipeline
TEST(ContractTest, Phase2_CppTrtInferencerEndToEnd) {
    fs::path root = fs::path(PROTOA_SOURCE_DIR);
    fs::path out_dir = root / "output" / "trt_images";
    fs::path csv_file = root / "output" / "trt_results.csv";

    std::error_code ec;
    fs::remove_all(out_dir, ec);
    fs::remove(csv_file, ec);

    // 1. Direct C-ABI contract check on cpp_trt_inferencer.dll
    {
        protoa::OsLibrary lib;
        std::string err;
        fs::path dll_path = fs::path("cpp_trt_inferencer.dll");
        if (!fs::exists(dll_path)) {
            char exe_buf[MAX_PATH] = {0};
            GetModuleFileNameA(nullptr, exe_buf, MAX_PATH);
            dll_path = fs::path(exe_buf).parent_path() / "cpp_trt_inferencer.dll";
        }
        ASSERT_TRUE(lib.open(dll_path.string(), err)) << err;
        void* sym = lib.symbol("core_create_module", err);
        ASSERT_NE(sym, nullptr) << err;
        auto create_fn = reinterpret_cast<CoreCreateModuleFn>(sym);
        CoreModule* mod = nullptr;
        ASSERT_EQ(create_fn(&mod), CORE_OK);
        ASSERT_NE(mod, nullptr);
        CoreModuleInfo info{};
        ASSERT_EQ(mod->get_info(mod, &info), CORE_OK);
        EXPECT_EQ(info.abi_major, CORE_SDK_ABI_MAJOR);
        EXPECT_EQ(info.abi_minor, CORE_SDK_ABI_MINOR);
        EXPECT_STREQ(info.name, "cpp_trt_inferencer");
        mod->destroy(mod);
    }

    // 2. Full 4-stage E2E pipeline (image_replay -> cpp_trt_inferencer -> cpp_visualizer -> result_saver)
    const size_t n_imgs = count_input_images(root / "data" / "input_images");
    ASSERT_GE(n_imgs, 5u);

    fs::path manifest = root / "manifests" / "inference_cpp_trt_manifest.yaml";
    protoa::CoreBootstrap bootstrap;
    protoa::BootstrapReport report = bootstrap.run(manifest.string(), "sil", 30000);

    EXPECT_EQ(report.final_status, CORE_OK) << report.error_message;
    EXPECT_EQ(report.total_packets_pushed, n_imgs * 3);
    EXPECT_EQ(report.total_packets_delivered, n_imgs * 3);
    EXPECT_EQ(report.total_packets_dropped, 0u);

    for (int i = 1; i <= 5; ++i) {
        fs::path img_path = out_dir / ("proc_sample_0" + std::to_string(i) + ".png");
        EXPECT_TRUE(fs::exists(img_path)) << "Missing trt output image: " << img_path;
        EXPECT_GT(fs::file_size(img_path), 0u);
    }

    ASSERT_TRUE(fs::exists(csv_file));
    std::ifstream ifs(csv_file);
    std::vector<std::string> lines;
    std::string line;
    while (std::getline(ifs, line)) {
        if (!line.empty()) {
            lines.push_back(line);
        }
    }
    ASSERT_EQ(lines.size(), n_imgs + 1);
    EXPECT_EQ(lines[0], "packet_id,filename,width,height,bbox_x,bbox_y,bbox_w,bbox_h,process_ms");
    EXPECT_TRUE(fs::exists(root / "runtime" / "trt_cache" / "yolov11l_fp16.engine"));
}
#endif
