#include "pipeline_bus.h"

#include <utility>

namespace protoa {

PipelineBus::PipelineBus(std::string from_id,
                         std::string to_id,
                         size_t capacity,
                         OverflowPolicy policy,
                         CoreModule* target_module)
    : from_id_(std::move(from_id)),
      to_id_(std::move(to_id)),
      capacity_(capacity == 0 ? 16 : capacity),
      policy_(policy),
      target_module_(target_module),
      ring_(capacity_) {}

PipelineBus::~PipelineBus() {
    stop_and_drain();
    std::lock_guard<std::mutex> lock(mutex_);
    while (count_ > 0) {
        release_packet(ring_[head_]);
        head_ = (head_ + 1) % capacity_;
        --count_;
    }
}

void PipelineBus::release_packet(const CorePacket& pkt) {
    if (pkt.release_fn) {
        pkt.release_fn(pkt.owner_ctx, &pkt);
    }
}

void PipelineBus::start() {
    std::lock_guard<std::mutex> lock(mutex_);
    if (worker_.joinable()) {
        return;
    }
    accepting_ = true;
    stopping_ = false;
    worker_ = std::thread(&PipelineBus::worker_loop, this);
}

void PipelineBus::stop_and_drain() {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!worker_.joinable()) {
            accepting_ = false;
            stopping_ = true;
            return;
        }
        accepting_ = false;
        stopping_ = true;
    }
    cv_not_full_.notify_all();
    cv_not_empty_.notify_all();
    if (worker_.joinable()) {
        worker_.join();
    }
}

CoreStatus PipelineBus::push(const CorePacket* packet) {
    if (!packet) {
        return CORE_ERR_INVALID_ARG;
    }

    std::unique_lock<std::mutex> lock(mutex_);
    if (!accepting_ || stopping_) {
        lock.unlock();
        release_packet(*packet);
        return CORE_ERR_NOT_INITIALIZED;
    }

    if (count_ == capacity_) {
        if (policy_ == OverflowPolicy::DropOldest) {
            release_packet(ring_[head_]);
            head_ = (head_ + 1) % capacity_;
            --count_;
            dropped_count_.fetch_add(1);
        } else {
            cv_not_full_.wait(lock, [this]() {
                return count_ < capacity_ || stopping_ || !accepting_;
            });
            if (stopping_ || !accepting_) {
                lock.unlock();
                release_packet(*packet);
                return CORE_ERR_NOT_INITIALIZED;
            }
        }
    }

    ring_[tail_] = *packet;
    tail_ = (tail_ + 1) % capacity_;
    ++count_;
    pushed_count_.fetch_add(1);

    lock.unlock();
    cv_not_empty_.notify_one();
    return CORE_OK;
}

CoreStatus PipelineBus::output_trampoline(void* bus_ctx, const CorePacket* packet) {
    auto* bus = static_cast<PipelineBus*>(bus_ctx);
    if (!bus) {
        if (packet && packet->release_fn) {
            packet->release_fn(packet->owner_ctx, packet);
        }
        return CORE_ERR_INVALID_ARG;
    }
    return bus->push(packet);
}

void PipelineBus::worker_loop() {
    while (true) {
        CorePacket pkt{};
        {
            std::unique_lock<std::mutex> lock(mutex_);
            cv_not_empty_.wait(lock, [this]() {
                return count_ > 0 || stopping_;
            });

            if (count_ == 0 && stopping_) {
                break;
            }

            pkt = ring_[head_];
            head_ = (head_ + 1) % capacity_;
            --count_;
        }
        cv_not_full_.notify_one();

        if (target_module_ && target_module_->push_input) {
            target_module_->push_input(target_module_, &pkt);
            delivered_count_.fetch_add(1);
        }
        release_packet(pkt);
    }
}

} // namespace protoa
