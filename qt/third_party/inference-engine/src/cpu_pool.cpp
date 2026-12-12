#include "cpu_pool.hpp"

#include <algorithm>
#include <condition_variable>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

namespace ih {

struct CpuWorkerPool::Impl {
    explicit Impl(int requested) : count(std::max(1, requested)) {
        threads.reserve(static_cast<size_t>(count));
        for (int id = 0; id < count; ++id) {
            threads.emplace_back([this, id]() { worker(id); });
        }
    }

    ~Impl() {
        {
            std::lock_guard<std::mutex> lock(mutex);
            stop = true;
        }
        work_cv.notify_all();
        for (std::thread & thread : threads) {
            if (thread.joinable()) thread.join();
        }
    }

    void worker(int id) {
        uint64_t seen = 0;
        std::unique_lock<std::mutex> lock(mutex);
        while (!stop) {
            work_cv.wait(lock, [&]() { return stop || generation != seen; });
            if (stop) return;
            seen = generation;
            const std::function<void(int64_t, int64_t)> fn = job;
            const int64_t first = begin;
            const int64_t last = end;
            const int workers = count;
            lock.unlock();
            const int64_t total = last - first;
            const int64_t chunk = (total + workers - 1) / workers;
            const int64_t lo = first + static_cast<int64_t>(id) * chunk;
            const int64_t hi = std::min(last, lo + chunk);
            if (lo < hi) fn(lo, hi);
            lock.lock();
            if (--pending == 0) done_cv.notify_one();
        }
    }

    void run(int64_t first, int64_t last,
             const std::function<void(int64_t, int64_t)> & fn) {
        std::unique_lock<std::mutex> lock(mutex);
        done_cv.wait(lock, [&]() { return !busy; });
        busy = true;
        job = fn;
        begin = first;
        end = last;
        pending = count;
        ++generation;
        work_cv.notify_all();
        done_cv.wait(lock, [&]() { return pending == 0; });
        busy = false;
        job = nullptr;
    }

    const int count;
    std::vector<std::thread> threads;
    std::mutex mutex;
    std::condition_variable work_cv;
    std::condition_variable done_cv;
    std::function<void(int64_t, int64_t)> job;
    int64_t begin = 0;
    int64_t end = 0;
    uint64_t generation = 0;
    int pending = 0;
    bool busy = false;
    bool stop = false;
};

CpuWorkerPool::CpuWorkerPool(int workers) : impl_(std::make_unique<Impl>(workers)) {}

CpuWorkerPool::~CpuWorkerPool() = default;

int CpuWorkerPool::workers() const { return impl_->count; }

void CpuWorkerPool::parallel_for(int64_t begin, int64_t end,
                                 const std::function<void(int64_t, int64_t)> & fn) {
    if (begin >= end) return;
    impl_->run(begin, end, fn);
}

} // namespace ih
