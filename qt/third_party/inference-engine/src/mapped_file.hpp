#pragma once

#include <cstdint>
#include <string>

namespace ih {

// Read-only memory mapping of a model file. The mapping is shared by every
// tensor that lives in the shard, so quantized CPU weights and GPU uploads can
// read the file directly instead of materializing a private copy.
//
// On platforms without mmap (or when mapping fails) valid() stays false and
// callers fall back to GgufModel::tensor_bytes().
class MappedFile {
public:
    explicit MappedFile(std::string path);
    ~MappedFile();

    MappedFile(MappedFile && other) noexcept;
    MappedFile & operator=(MappedFile && other) noexcept;
    MappedFile(const MappedFile &) = delete;
    MappedFile & operator=(const MappedFile &) = delete;

    bool valid() const { return data_ != nullptr; }
    const uint8_t * data() const { return data_; }
    uint64_t size() const { return size_; }
    const std::string & path() const { return path_; }

    // Drops the resident pages while keeping the mapping valid. The next
    // access faults them back from the file. Used after a GPU upload so the
    // process does not keep the whole GGUF resident.
    void drop_pages() const noexcept;
    void drop_range(uint64_t offset, uint64_t length) const noexcept;

private:
    void reset() noexcept;

    std::string path_;
    const uint8_t * data_ = nullptr;
    uint64_t size_ = 0;
};

} // namespace ih
