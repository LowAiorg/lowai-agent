#pragma once

#include <cstdint>
#include <functional>
#include <memory>

namespace ih {

// Persistent CPU worker pool. One parallel_for call at a time; threads are
// created once and reused, avoiding a fresh OpenMP team per expert matvec.
class CpuWorkerPool {
public:
    explicit CpuWorkerPool(int workers);
    ~CpuWorkerPool();
    CpuWorkerPool(const CpuWorkerPool &) = delete;
    CpuWorkerPool & operator=(const CpuWorkerPool &) = delete;

    int workers() const;
    void parallel_for(int64_t begin, int64_t end,
                      const std::function<void(int64_t, int64_t)> & fn);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace ih
