#include "core_bootstrap.h"

#include <iostream>
#include <string>

namespace {

void print_usage(const char* prog) {
    std::cout << "Usage: " << prog << " --manifest <path> [--profile <sil|hil>] [--max-run-ms <ms>]\n";
}

} // namespace

int main(int argc, char* argv[]) {
    std::string manifest_path;
    std::string profile;
    uint64_t max_run_ms = 0;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--manifest" && i + 1 < argc) {
            manifest_path = argv[++i];
        } else if (arg == "--profile" && i + 1 < argc) {
            profile = argv[++i];
        } else if (arg == "--max-run-ms" && i + 1 < argc) {
            max_run_ms = std::stoull(argv[++i]);
        } else if (arg == "--help" || arg == "-h") {
            print_usage(argv[0]);
            return 0;
        } else {
            std::cerr << "Unknown argument: " << arg << "\n";
            print_usage(argv[0]);
            return 1;
        }
    }

    if (manifest_path.empty()) {
        std::cerr << "Error: --manifest is required.\n";
        print_usage(argv[0]);
        return 1;
    }

    protoa::CoreBootstrap bootstrap;
    protoa::BootstrapReport report = bootstrap.run(manifest_path, profile, max_run_ms);

    if (report.final_status != CORE_OK) {
        std::cerr << "[CoreBootstrap] Exiting with error (" << report.final_status
                  << "): " << report.error_message << "\n";
        return static_cast<int>(report.final_status);
    }

    std::cout << "[CoreBootstrap] Completed cleanly. Delivered="
              << report.total_packets_delivered
              << ", Dropped=" << report.total_packets_dropped << "\n";
    return 0;
}
