#pragma once

#include "core_sdk_abi.h"
#include "pipeline_bus.h"

#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace protoa {

/**
 * OS-agnostic dynamic library wrapper.
 * Windows: LoadLibraryA / GetProcAddress / FreeLibrary
 * POSIX:   dlopen / dlsym / dlclose
 */
class OsLibrary {
public:
    OsLibrary() = default;
    ~OsLibrary();

    OsLibrary(const OsLibrary&) = delete;
    OsLibrary& operator=(const OsLibrary&) = delete;
    OsLibrary(OsLibrary&& other) noexcept;
    OsLibrary& operator=(OsLibrary&& other) noexcept;

    bool open(const std::string& path, std::string& out_error);
    void* symbol(const std::string& name, std::string& out_error) const;
    void close();
    bool is_open() const { return handle_ != nullptr; }

private:
    void* handle_ = nullptr;
};

struct ModuleSpec {
    std::string id;
    std::string role; // "source", "sink", "processor"
    std::string config_path;
    std::string dll_path;
};

struct EdgeSpec {
    std::string from;
    std::string to;
    size_t queue_capacity = 16;
    OverflowPolicy overflow_policy = OverflowPolicy::DropOldest;
};

struct BootstrapReport {
    CoreStatus final_status = CORE_OK;
    bool abi_mismatch_blocked = false;
    bool watchdog_triggered_estop = false;
    uint64_t watchdog_reaction_ms = 0;
    uint64_t total_packets_pushed = 0;
    uint64_t total_packets_delivered = 0;
    uint64_t total_packets_dropped = 0;
    std::string error_message;
    std::vector<std::string> lifecycle_log;
};

class CoreBootstrap {
public:
    CoreBootstrap() = default;
    ~CoreBootstrap();

    CoreBootstrap(const CoreBootstrap&) = delete;
    CoreBootstrap& operator=(const CoreBootstrap&) = delete;

    /**
     * Runs all 5 lifecycle stages:
     * 1. Preflight (manifest parsing & validation)
     * 2. Load & ABI verification
     * 3. Wire & Start (Sink first -> Source last)
     * 4. Watchdog monitoring (50ms poll, <500ms Safe Stop on E-Stop/Fault)
     * 5. Reverse-order safe shutdown (Source stop -> drain -> Sink stop -> destroy/unload)
     *
     * max_run_ms == 0 means run until sources finish or watchdog/stop is triggered.
     */
    BootstrapReport run(const std::string& manifest_path,
                        const std::string& profile_override = "",
                        uint64_t max_run_ms = 0);

    void request_stop();

private:
    struct LoadedModule {
        ModuleSpec spec;
        OsLibrary lib;
        CoreModule* handle = nullptr;
        CoreModuleInfo info{};
    };

    bool stage1_preflight(const std::string& manifest_path,
                          const std::string& profile_override,
                          BootstrapReport& report);
    bool stage2_load_and_verify(BootstrapReport& report);
    bool stage3_wire_and_start(BootstrapReport& report);
    void stage4_monitor(uint64_t max_run_ms, BootstrapReport& report);
    void stage5_reverse_shutdown(BootstrapReport& report);

    std::string resolve_path(const std::string& raw_path) const;
    static std::string executable_dir();
    void log_event(BootstrapReport& report, const std::string& msg);

    std::string manifest_dir_;
    std::string active_profile_;
    uint32_t watchdog_poll_ms_ = 50;
    uint32_t watchdog_stop_timeout_ms_ = 500;

    std::vector<ModuleSpec> module_specs_;
    std::vector<EdgeSpec> edge_specs_;

    std::vector<std::unique_ptr<LoadedModule>> modules_;
    std::unordered_map<std::string, LoadedModule*> module_map_;
    std::vector<std::unique_ptr<PipelineBus>> buses_;

    std::atomic<bool> stop_requested_{false};
    std::mutex log_mutex_;
};

} // namespace protoa
