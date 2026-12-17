#include "core_bootstrap.h"

#include <yaml-cpp/yaml.h>

#include <chrono>
#include <filesystem>
#include <iostream>
#include <sstream>
#include <thread>

#if defined(_WIN32) || defined(_WIN64)
  #define WIN32_LEAN_AND_MEAN
  #include <windows.h>
#else
  #include <dlfcn.h>
  #include <unistd.h>
#endif

namespace fs = std::filesystem;

namespace protoa {

// ============================================================================
// OsLibrary (OS Dynamic Loader Wrapper)
// ============================================================================

OsLibrary::~OsLibrary() {
    close();
}

OsLibrary::OsLibrary(OsLibrary&& other) noexcept : handle_(other.handle_) {
    other.handle_ = nullptr;
}

OsLibrary& OsLibrary::operator=(OsLibrary&& other) noexcept {
    if (this != &other) {
        close();
        handle_ = other.handle_;
        other.handle_ = nullptr;
    }
    return *this;
}

bool OsLibrary::open(const std::string& path, std::string& out_error) {
    close();
#if defined(_WIN32) || defined(_WIN64)
    // Register external runtime DLL directory (libs/) while keeping system PATH intact
    {
        std::vector<fs::path> lib_candidates;
        fs::path dll_p(path);
        if (dll_p.has_parent_path() && dll_p.parent_path().has_parent_path()) {
            lib_candidates.push_back(dll_p.parent_path().parent_path() / "libs");
        }
        char exe_buf[MAX_PATH] = {0};
        DWORD exe_len = GetModuleFileNameA(nullptr, exe_buf, MAX_PATH);
        if (exe_len > 0 && exe_len < MAX_PATH) {
            fs::path exe_dir = fs::path(exe_buf).parent_path();
            if (exe_dir.has_parent_path()) {
                lib_candidates.push_back(exe_dir.parent_path() / "libs");
                if (exe_dir.parent_path().has_parent_path()) {
                    lib_candidates.push_back(exe_dir.parent_path().parent_path() / "libs" / exe_dir.filename());
                }
            }
        }
        lib_candidates.push_back(fs::current_path() / "libs");

        for (const auto& cand : lib_candidates) {
            std::error_code ec;
            if (fs::exists(cand, ec) && fs::is_directory(cand, ec)) {
                SetDllDirectoryA(fs::absolute(cand, ec).string().c_str());
                break;
            }
        }
    }

    HMODULE mod = LoadLibraryA(path.c_str());
    if (!mod) {
        DWORD err = GetLastError();
        out_error = "LoadLibraryA failed for '" + path + "' (Win32 error " + std::to_string(err) + ")";
        return false;
    }
    handle_ = static_cast<void*>(mod);
    return true;
#else
    void* mod = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!mod) {
        const char* err = dlerror();
        out_error = std::string("dlopen failed for '") + path + "': " + (err ? err : "unknown");
        return false;
    }
    handle_ = mod;
    return true;
#endif
}

void* OsLibrary::symbol(const std::string& name, std::string& out_error) const {
    if (!handle_) {
        out_error = "Library is not open";
        return nullptr;
    }
#if defined(_WIN32) || defined(_WIN64)
    FARPROC proc = GetProcAddress(static_cast<HMODULE>(handle_), name.c_str());
    if (!proc) {
        DWORD err = GetLastError();
        out_error = "GetProcAddress failed for '" + name + "' (Win32 error " + std::to_string(err) + ")";
        return nullptr;
    }
    return reinterpret_cast<void*>(proc);
#else
    dlerror();
    void* sym = dlsym(handle_, name.c_str());
    const char* err = dlerror();
    if (err != nullptr || sym == nullptr) {
        out_error = std::string("dlsym failed for '") + name + "': " + (err ? err : "null symbol");
        return nullptr;
    }
    return sym;
#endif
}

void OsLibrary::close() {
    if (!handle_) {
        return;
    }
#if defined(_WIN32) || defined(_WIN64)
    FreeLibrary(static_cast<HMODULE>(handle_));
#else
    dlclose(handle_);
#endif
    handle_ = nullptr;
}

// ============================================================================
// CoreBootstrap
// ============================================================================

CoreBootstrap::~CoreBootstrap() {
    BootstrapReport dummy;
    stage5_reverse_shutdown(dummy);
}

void CoreBootstrap::request_stop() {
    stop_requested_.store(true);
}

std::string CoreBootstrap::executable_dir() {
#if defined(_WIN32) || defined(_WIN64)
    char buf[MAX_PATH] = {0};
    DWORD len = GetModuleFileNameA(nullptr, buf, MAX_PATH);
    if (len > 0 && len < MAX_PATH) {
        return fs::path(buf).parent_path().string();
    }
#endif
    return fs::current_path().string();
}

std::string CoreBootstrap::resolve_path(const std::string& raw_path) const {
    fs::path p(raw_path);
    if (p.is_absolute() && fs::exists(p)) {
        return p.string();
    }
    if (fs::exists(p)) {
        return fs::absolute(p).string();
    }
    if (!manifest_dir_.empty()) {
        fs::path from_manifest = fs::path(manifest_dir_) / p;
        if (fs::exists(from_manifest)) {
            return fs::absolute(from_manifest).string();
        }
        fs::path from_manifest_parent = fs::path(manifest_dir_).parent_path() / p;
        if (fs::exists(from_manifest_parent)) {
            return fs::absolute(from_manifest_parent).string();
        }
    }
    fs::path from_exe = fs::path(executable_dir()) / p.filename();
    if (fs::exists(from_exe)) {
        return fs::absolute(from_exe).string();
    }
    return raw_path;
}

void CoreBootstrap::log_event(BootstrapReport& report, const std::string& msg) {
    std::lock_guard<std::mutex> lock(log_mutex_);
    report.lifecycle_log.push_back(msg);
    std::cout << "[CoreBootstrap] " << msg << "\n";
}

BootstrapReport CoreBootstrap::run(const std::string& manifest_path,
                                   const std::string& profile_override,
                                   uint64_t max_run_ms) {
    BootstrapReport report;
    stop_requested_.store(false);
    module_specs_.clear();
    edge_specs_.clear();
    modules_.clear();
    module_map_.clear();
    buses_.clear();

    if (!stage1_preflight(manifest_path, profile_override, report)) {
        return report;
    }

    if (!stage2_load_and_verify(report)) {
        stage5_reverse_shutdown(report);
        return report;
    }

    if (!stage3_wire_and_start(report)) {
        stage5_reverse_shutdown(report);
        return report;
    }

    stage4_monitor(max_run_ms, report);
    stage5_reverse_shutdown(report);
    return report;
}

bool CoreBootstrap::stage1_preflight(const std::string& manifest_path,
                                     const std::string& profile_override,
                                     BootstrapReport& report) {
    log_event(report, "Stage 1: Preflight - loading manifest: " + manifest_path);

    std::string resolved_manifest = resolve_path(manifest_path);
    if (!fs::exists(resolved_manifest)) {
        report.final_status = CORE_ERR_CONFIG;
        report.error_message = "Manifest file not found: " + manifest_path;
        log_event(report, "ERROR: " + report.error_message);
        return false;
    }
    manifest_dir_ = fs::path(resolved_manifest).parent_path().string();

    try {
        YAML::Node root = YAML::LoadFile(resolved_manifest);

        if (!profile_override.empty()) {
            active_profile_ = profile_override;
        } else if (root["active_profile"]) {
            active_profile_ = root["active_profile"].as<std::string>();
        } else {
            active_profile_ = "sil";
        }
        log_event(report, "Active profile: " + active_profile_);

        if (root["watchdog"]) {
            const auto& wd = root["watchdog"];
            if (wd["poll_interval_ms"]) {
                watchdog_poll_ms_ = wd["poll_interval_ms"].as<uint32_t>();
            }
            if (wd["stop_timeout_ms"]) {
                watchdog_stop_timeout_ms_ = wd["stop_timeout_ms"].as<uint32_t>();
            }
        }

        if (!root["modules"] || !root["modules"].IsSequence()) {
            report.final_status = CORE_ERR_CONFIG;
            report.error_message = "Manifest missing 'modules' sequence";
            return false;
        }

        for (const auto& m : root["modules"]) {
            ModuleSpec spec;
            spec.id = m["id"].as<std::string>();
            spec.role = m["role"] ? m["role"].as<std::string>() : "processor";
            if (m["config"]) {
                spec.config_path = resolve_path(m["config"].as<std::string>());
            }
            if (m["dll_by_profile"] && m["dll_by_profile"][active_profile_]) {
                spec.dll_path = resolve_path(m["dll_by_profile"][active_profile_].as<std::string>());
            } else if (m["dll"]) {
                spec.dll_path = resolve_path(m["dll"].as<std::string>());
            } else {
                report.final_status = CORE_ERR_CONFIG;
                report.error_message = "No DLL specified for module '" + spec.id + "' under profile '" + active_profile_ + "'";
                return false;
            }
            module_specs_.push_back(std::move(spec));
        }

        if (root["pipeline_graph"] && root["pipeline_graph"].IsSequence()) {
            for (const auto& e : root["pipeline_graph"]) {
                EdgeSpec edge;
                edge.from = e["from"].as<std::string>();
                edge.to = e["to"].as<std::string>();
                edge.queue_capacity = e["queue_capacity"] ? e["queue_capacity"].as<size_t>() : 16;
                std::string policy_str = e["overflow_policy"] ? e["overflow_policy"].as<std::string>() : "drop_oldest";
                if (policy_str == "block") {
                    edge.overflow_policy = OverflowPolicy::Block;
                } else {
                    edge.overflow_policy = OverflowPolicy::DropOldest;
                }
                edge_specs_.push_back(std::move(edge));
            }
        }
    } catch (const YAML::Exception& ex) {
        report.final_status = CORE_ERR_CONFIG;
        report.error_message = std::string("YAML parse error: ") + ex.what();
        log_event(report, "ERROR: " + report.error_message);
        return false;
    }

    return true;
}

bool CoreBootstrap::stage2_load_and_verify(BootstrapReport& report) {
    log_event(report, "Stage 2: Loading DLLs and verifying C-ABI v" +
                          std::to_string(CORE_SDK_ABI_MAJOR) + "." +
                          std::to_string(CORE_SDK_ABI_MINOR));

    for (const auto& spec : module_specs_) {
        auto mod = std::make_unique<LoadedModule>();
        mod->spec = spec;

        std::string err;
        if (!mod->lib.open(spec.dll_path, err)) {
            report.final_status = CORE_ERR_CONFIG;
            report.error_message = err;
            log_event(report, "ERROR: " + err);
            return false;
        }

        void* sym = mod->lib.symbol("core_create_module", err);
        if (!sym) {
            report.final_status = CORE_ERR_ABI_MISMATCH;
            report.error_message = err;
            log_event(report, "ERROR: " + err);
            return false;
        }

        auto create_fn = reinterpret_cast<CoreCreateModuleFn>(sym);
        CoreStatus st = create_fn(&mod->handle);
        if (st != CORE_OK || !mod->handle || !mod->handle->get_info) {
            report.final_status = (st != CORE_OK) ? st : CORE_ERR_INTERNAL;
            report.error_message = "core_create_module failed for '" + spec.id + "'";
            log_event(report, "ERROR: " + report.error_message);
            return false;
        }

        st = mod->handle->get_info(mod->handle, &mod->info);
        if (st != CORE_OK) {
            report.final_status = st;
            report.error_message = "get_info failed for '" + spec.id + "'";
            log_event(report, "ERROR: " + report.error_message);
            return false;
        }

        if (mod->info.abi_major != CORE_SDK_ABI_MAJOR) {
            report.final_status = CORE_ERR_ABI_MISMATCH;
            report.abi_mismatch_blocked = true;
            std::ostringstream oss;
            oss << "ABI mismatch blocked for module '" << spec.id << "' ("
                << (mod->info.name ? mod->info.name : "unknown") << "): expected major "
                << CORE_SDK_ABI_MAJOR << ", got " << mod->info.abi_major;
            report.error_message = oss.str();
            log_event(report, "BLOCKED: " + report.error_message);
            // Keep mod in modules_ so stage5 destroys/unloads cleanly
            modules_.push_back(std::move(mod));
            return false;
        }

        st = mod->handle->init(mod->handle, spec.config_path.empty() ? nullptr : spec.config_path.c_str());
        if (st != CORE_OK) {
            report.final_status = st;
            report.error_message = "init failed for module '" + spec.id + "' with status " + std::to_string(st);
            log_event(report, "ERROR: " + report.error_message);
            modules_.push_back(std::move(mod));
            return false;
        }

        log_event(report, "Loaded & initialized '" + spec.id + "' (" +
                              (mod->info.name ? mod->info.name : "") + " v" +
                              (mod->info.version ? mod->info.version : "") + ")");
        module_map_[spec.id] = mod.get();
        modules_.push_back(std::move(mod));
    }

    return true;
}

bool CoreBootstrap::stage3_wire_and_start(BootstrapReport& report) {
    log_event(report, "Stage 3: Wiring pipeline_graph and starting modules (Sink -> Source)");

    for (const auto& edge : edge_specs_) {
        auto it_from = module_map_.find(edge.from);
        auto it_to = module_map_.find(edge.to);
        if (it_from == module_map_.end() || it_to == module_map_.end()) {
            report.final_status = CORE_ERR_CONFIG;
            report.error_message = "Invalid pipeline_graph edge: " + edge.from + " -> " + edge.to;
            log_event(report, "ERROR: " + report.error_message);
            return false;
        }

        auto bus = std::make_unique<PipelineBus>(
            edge.from, edge.to, edge.queue_capacity, edge.overflow_policy, it_to->second->handle);

        CoreStatus st = it_from->second->handle->set_output_cb(
            it_from->second->handle, &PipelineBus::output_trampoline, bus.get());
        if (st != CORE_OK) {
            report.final_status = st;
            report.error_message = "set_output_cb failed for '" + edge.from + "'";
            log_event(report, "ERROR: " + report.error_message);
            return false;
        }

        bus->start();
        buses_.push_back(std::move(bus));
        log_event(report, "Wired edge: " + edge.from + " -> " + edge.to);
    }

    // Start Sink / non-source modules first
    for (const auto& mod : modules_) {
        if (mod->spec.role != "source") {
            CoreStatus st = mod->handle->start(mod->handle);
            if (st != CORE_OK) {
                report.final_status = st;
                report.error_message = "start failed for sink/processor '" + mod->spec.id + "'";
                return false;
            }
            log_event(report, "Started sink/processor: " + mod->spec.id);
        }
    }

    // Start Source modules last
    for (const auto& mod : modules_) {
        if (mod->spec.role == "source") {
            CoreStatus st = mod->handle->start(mod->handle);
            if (st != CORE_OK) {
                report.final_status = st;
                report.error_message = "start failed for source '" + mod->spec.id + "'";
                return false;
            }
            log_event(report, "Started source: " + mod->spec.id);
        }
    }

    return true;
}

void CoreBootstrap::stage4_monitor(uint64_t max_run_ms, BootstrapReport& report) {
    log_event(report, "Stage 4: Watchdog monitoring active (poll=" +
                          std::to_string(watchdog_poll_ms_) + "ms)");

    auto start_tp = std::chrono::steady_clock::now();

    while (!stop_requested_.load()) {
        bool any_source_running = false;
        bool has_source = false;

        for (const auto& mod : modules_) {
            CoreHealth health{};
            CoreStatus st = mod->handle->get_health(mod->handle, &health);

            if (st == CORE_ERR_FATAL_ESTOP || st == CORE_ERR_FAULT ||
                health.state == CORE_STATE_ESTOP || health.state == CORE_STATE_FAULT ||
                health.last_error == CORE_ERR_FATAL_ESTOP) {
                auto estop_detected_tp = std::chrono::steady_clock::now();
                report.watchdog_triggered_estop = true;
                report.final_status = (st != CORE_OK) ? st : health.last_error;
                if (report.final_status == CORE_OK) {
                    report.final_status = CORE_ERR_FATAL_ESTOP;
                }
                report.error_message = std::string("Watchdog detected Fault/E-Stop in '") +
                                       mod->spec.id + "': " + health.last_error_msg;
                log_event(report, "WATCHDOG ALERT: " + report.error_message);

                // Measure reaction time up to safe stop initiation
                auto reaction = std::chrono::duration_cast<std::chrono::milliseconds>(
                    std::chrono::steady_clock::now() - estop_detected_tp);
                report.watchdog_reaction_ms = static_cast<uint64_t>(reaction.count());
                return;
            }

            if (mod->spec.role == "source") {
                has_source = true;
                if (health.state == CORE_STATE_RUNNING) {
                    any_source_running = true;
                }
            }
        }

        if (has_source && !any_source_running) {
            log_event(report, "All source modules completed; initiating clean shutdown");
            return;
        }

        if (max_run_ms > 0) {
            auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::steady_clock::now() - start_tp);
            if (static_cast<uint64_t>(elapsed.count()) >= max_run_ms) {
                log_event(report, "Max run duration reached (" + std::to_string(max_run_ms) + "ms)");
                return;
            }
        }

        std::this_thread::sleep_for(std::chrono::milliseconds(watchdog_poll_ms_));
    }
}

void CoreBootstrap::stage5_reverse_shutdown(BootstrapReport& report) {
    if (modules_.empty() && buses_.empty()) {
        return;
    }

    auto shutdown_start = std::chrono::steady_clock::now();
    log_event(report, "Stage 5: Reverse-order safe shutdown");

    // 1. Stop Source modules first
    for (const auto& mod : modules_) {
        if (mod->handle && mod->spec.role == "source") {
            mod->handle->stop(mod->handle);
            log_event(report, "Stopped source: " + mod->spec.id);
        }
    }

    // 2. Drain remaining packets in PipelineBuses
    for (const auto& bus : buses_) {
        bus->stop_and_drain();
        report.total_packets_pushed += bus->pushed_count();
        report.total_packets_delivered += bus->delivered_count();
        report.total_packets_dropped += bus->dropped_count();
        log_event(report, "Drained bus " + bus->from_id() + " -> " + bus->to_id() +
                              " (pushed=" + std::to_string(bus->pushed_count()) +
                              ", delivered=" + std::to_string(bus->delivered_count()) +
                              ", dropped=" + std::to_string(bus->dropped_count()) + ")");
    }
    buses_.clear();

    // 3. Stop Sink / non-source modules
    for (const auto& mod : modules_) {
        if (mod->handle && mod->spec.role != "source") {
            mod->handle->stop(mod->handle);
            log_event(report, "Stopped sink/processor: " + mod->spec.id);
        }
    }

    // 4. Destroy and unload in reverse order
    for (auto it = modules_.rbegin(); it != modules_.rend(); ++it) {
        auto& mod = *it;
        if (mod->handle && mod->handle->destroy) {
            mod->handle->destroy(mod->handle);
            mod->handle = nullptr;
        }
        mod->lib.close();
        log_event(report, "Destroyed & unloaded: " + mod->spec.id);
    }
    modules_.clear();
    module_map_.clear();

    if (report.watchdog_triggered_estop) {
        auto total_stop = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - shutdown_start);
        report.watchdog_reaction_ms += static_cast<uint64_t>(total_stop.count());
        log_event(report, "Safe Stop completed in " + std::to_string(report.watchdog_reaction_ms) + "ms");
    }
}

} // namespace protoa
