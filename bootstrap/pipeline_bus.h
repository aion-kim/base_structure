#pragma once

#include "core_sdk_abi.h"

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace protoa {

enum class OverflowPolicy {
    DropOldest,
    Block
};

class PipelineBus {
public:
    PipelineBus(std::string from_id,
                std::string to_id,
                size_t capacity,
                OverflowPolicy policy,
                CoreModule* target_module);
    ~PipelineBus();

    PipelineBus(const PipelineBus&) = delete;
    PipelineBus& operator=(const PipelineBus&) = delete;

    void start();
    void stop_and_drain();

    CoreStatus push(const CorePacket* packet);

    static CoreStatus output_trampoline(void* bus_ctx, const CorePacket* packet);

    uint64_t pushed_count() const { return pushed_count_.load(); }
    uint64_t delivered_count() const { return delivered_count_.load(); }
    uint64_t dropped_count() const { return dropped_count_.load(); }
    const std::string& from_id() const { return from_id_; }
    const std::string& to_id() const { return to_id_; }

private:
    void worker_loop();
    static void release_packet(const CorePacket& pkt);

    std::string from_id_;
    std::string to_id_;
    size_t capacity_;
    OverflowPolicy policy_;
    CoreModule* target_module_;

    std::vector<CorePacket> ring_;
    size_t head_ = 0;
    size_t tail_ = 0;
    size_t count_ = 0;

    mutable std::mutex mutex_;
    std::condition_variable cv_not_empty_;
    std::condition_variable cv_not_full_;

    bool accepting_ = false;
    bool stopping_ = false;
    std::thread worker_;

    std::atomic<uint64_t> pushed_count_{0};
    std::atomic<uint64_t> delivered_count_{0};
    std::atomic<uint64_t> dropped_count_{0};
};

} // namespace protoa
