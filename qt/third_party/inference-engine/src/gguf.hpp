#pragma once

#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "json.hpp"
#include "mapped_file.hpp"

namespace ih {

enum class MetaType : uint32_t {
    u8 = 0,
    i8 = 1,
    u16 = 2,
    i16 = 3,
    u32 = 4,
    i32 = 5,
    f32 = 6,
    boolean = 7,
    string = 8,
    array = 9,
    u64 = 10,
    i64 = 11,
    f64 = 12,
};

struct MetaValue {
    MetaType type = MetaType::u32;
    bool boolean_value = false;
    uint64_t unsigned_value = 0;
    int64_t signed_value = 0;
    double float_value = 0.0;
    std::string string_value;
    MetaType array_item_type = MetaType::u32;
    std::vector<MetaValue> array_values;

    bool is_array() const { return type == MetaType::array; }
    bool is_string() const { return type == MetaType::string; }
    bool is_integer() const;
    bool is_float() const;
    int64_t as_int(const std::string & context) const;
    uint64_t as_uint(const std::string & context) const;
    double as_double(const std::string & context) const;
    const std::string & as_string(const std::string & context) const;
};

using Metadata = std::map<std::string, MetaValue>;

struct TensorInfo {
    std::string name;
    std::vector<uint64_t> shape;
    uint32_t ggml_type_id = 0;
    std::string type_name;
    uint64_t offset = 0;
    uint64_t nbytes = 0;
    size_t shard_index = 0;
    std::string shard_path;
    uint64_t absolute_offset = 0;

    uint64_t n_elements() const;
    uint64_t ne0() const { return shape.empty() ? 0 : shape[0]; }
    Json describe() const;
};

// Read-only view over a tensor's bytes inside its shard mapping. The owner
// keeps the mapping alive even if the GgufModel goes away.
struct TensorView {
    const uint8_t * data = nullptr;
    uint64_t size = 0;
    std::shared_ptr<const MappedFile> owner;

    bool valid() const { return data != nullptr; }
    explicit operator bool() const { return valid(); }
};

struct ShardInfo {
    std::string path;
    size_t index = 0;
    uint64_t size_bytes = 0;
    std::optional<std::string> sha256;
    uint64_t data_offset = 0;
    uint64_t tensor_count = 0;
    uint32_t gguf_version = 0;

    Json describe() const;
};

// GGUF v2/v3 reader. It validates the container, metadata value types,
// descriptor shapes and quantized block divisibility, tensor offsets and
// non-overlapping ranges before exposing a single tensor byte.
class GgufModel {
public:
    explicit GgufModel(std::string path, std::optional<std::string> expected_sha256 = std::nullopt,
                       bool compute_sha256 = true);

    void open();

    const Metadata & metadata() const;
    const std::vector<TensorInfo> & tensors() const;
    const TensorInfo & tensor(const std::string & name) const;
    bool has_tensor(const std::string & name) const;
    // Zero-copy view over the shard mapping. Returns an invalid view when the
    // platform has no mmap or the mapping failed; callers can fall back to
    // tensor_bytes().
    TensorView tensor_view(const std::string & name) const;
    std::shared_ptr<const MappedFile> shard_mapping(size_t shard_index) const;
    // Drops resident mapping pages (the mappings stay valid and fault back on
    // demand). Useful after uploading all weights to a device.
    void drop_mapping_pages() const;
    void drop_tensor_pages(const std::string & name) const;
    std::vector<uint8_t> tensor_bytes(const std::string & name) const;
    const std::vector<ShardInfo> & shards() const;

    const std::string & path() const { return path_; }
    uint32_t version() const { return version_; }
    uint64_t alignment() const { return alignment_; }
    uint64_t data_offset() const { return data_offset_; }
    size_t metadata_kv_count() const { return metadata_kv_count_; }
    std::optional<std::string> architecture() const;
    std::map<std::string, int64_t> tensor_types() const;
    uint64_t tensor_bytes_total() const;
    uint64_t size_bytes() const;

    Json manifest(bool include_tensors, bool include_metadata_preview,
                  int metadata_preview_items = 8) const;
    Json metadata_json(int preview_items) const;
    std::string metadata_digest() const;

private:
    std::string path_;
    std::optional<std::string> expected_sha256_;
    bool compute_sha256_ = true;
    bool opened_ = false;

    std::vector<std::string> shard_paths_;
    std::vector<ShardInfo> shards_;
    std::vector<std::shared_ptr<MappedFile>> mappings_;
    std::vector<TensorInfo> tensors_;
    std::map<std::string, size_t> tensor_index_;
    Metadata metadata_;
    uint32_t version_ = 0;
    uint64_t alignment_ = 32;
    uint64_t data_offset_ = 0;
    size_t metadata_kv_count_ = 0;
    uint64_t expected_tensor_count_ = 0;

    void parse_shard(const std::string & shard_path, size_t shard_index);
};

std::vector<std::string> discover_shards(const std::string & path);
std::string normalize_sha256(const std::string & value);

Json metadata_value_to_json(const MetaValue & value, int preview_items, bool compress_arrays);

} // namespace ih
