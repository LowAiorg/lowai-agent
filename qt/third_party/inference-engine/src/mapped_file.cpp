#include "mapped_file.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <utility>

#if defined(__unix__) || defined(__APPLE__)
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace ih {

MappedFile::MappedFile(std::string path) : path_(std::move(path)) {
#if defined(__unix__) || defined(__APPLE__)
    // Escape hatch for A/B measurements and filesystems where mmap is not
    // desirable. IH_NO_MMAP=0 keeps mmap enabled.
    if (const char * disable = std::getenv("IH_NO_MMAP")) {
        if (*disable != '\0' && std::strcmp(disable, "0") != 0) {
            return;
        }
    }
    const int fd = ::open(path_.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        return;
    }
    struct stat status {};
    if (::fstat(fd, &status) != 0 || status.st_size <= 0) {
        ::close(fd);
        return;
    }
    const size_t bytes = static_cast<size_t>(status.st_size);
    void * mapped = ::mmap(nullptr, bytes, PROT_READ, MAP_PRIVATE, fd, 0);
    ::close(fd);
    if (mapped == MAP_FAILED) {
        return;
    }
    data_ = static_cast<const uint8_t *>(mapped);
    size_ = static_cast<uint64_t>(bytes);
#endif
}

MappedFile::~MappedFile() { reset(); }

MappedFile::MappedFile(MappedFile && other) noexcept
    : path_(std::move(other.path_)), data_(other.data_), size_(other.size_) {
    other.data_ = nullptr;
    other.size_ = 0;
}

MappedFile & MappedFile::operator=(MappedFile && other) noexcept {
    if (this != &other) {
        reset();
        path_ = std::move(other.path_);
        data_ = other.data_;
        size_ = other.size_;
        other.data_ = nullptr;
        other.size_ = 0;
    }
    return *this;
}

void MappedFile::drop_pages() const noexcept { drop_range(0, size_); }

void MappedFile::drop_range(uint64_t offset, uint64_t length) const noexcept {
#if defined(__unix__) || defined(__APPLE__)
#if defined(MADV_DONTNEED)
    if (data_ == nullptr || size_ == 0 || length == 0 || offset >= size_) {
        return;
    }
    const long page_value = ::sysconf(_SC_PAGESIZE);
    if (page_value <= 0) {
        return;
    }
    const uint64_t page = static_cast<uint64_t>(page_value);
    const uint64_t start = (offset / page) * page;
    const uint64_t end = std::min<uint64_t>(size_, offset + length);
    const uint64_t aligned_end = ((end + page - 1) / page) * page;
    if (aligned_end > start) {
        ::madvise(const_cast<uint8_t *>(data_) + start,
                  static_cast<size_t>(aligned_end - start), MADV_DONTNEED);
    }
#endif
#endif
}

void MappedFile::reset() noexcept {
#if defined(__unix__) || defined(__APPLE__)
    if (data_ != nullptr) {
        ::munmap(const_cast<uint8_t *>(data_), static_cast<size_t>(size_));
    }
#endif
    data_ = nullptr;
    size_ = 0;
}

} // namespace ih
