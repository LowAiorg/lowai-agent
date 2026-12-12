#include "gguf.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <regex>
#include <set>

#include "errors.hpp"
#include "ggml_types.hpp"
#include "sha256.hpp"

#include <sys/stat.h>
#include "util.hpp"

namespace ih {
namespace {

constexpr uint64_t kMaxStringBytes = 64ull * 1024 * 1024;
constexpr uint64_t kMaxArrayItems = 10ull * 1000 * 1000;
constexpr uint64_t kMaxTensors = 1000ull * 1000;
constexpr uint32_t kMaxDims = 8;
constexpr uint64_t kMaxAlignment = 1ull << 20;

std::string hash_cache_path(const std::string & path) {
    const char * cache = std::getenv("XDG_CACHE_HOME");
    std::string root = cache != nullptr && *cache != '\0'
                           ? std::string(cache)
                           : home_expand("~/.cache");
    const std::string directory = root + "/ihengine/sha256";
    try {
        make_directories(directory);
    } catch (const std::exception &) {
        return std::string();
    }
    return directory + "/" + Sha256::hex(path.data(), path.size()) + ".txt";
}

std::string sha256_file_cached(const std::string & path) {
    if (std::getenv("IH_NO_HASH_CACHE") != nullptr) return sha256_file_hex(path);
    struct stat status {};
    if (::stat(path.c_str(), &status) != 0) return sha256_file_hex(path);
    const std::string cache_path = hash_cache_path(path);
    if (cache_path.empty()) return sha256_file_hex(path);
    const std::string signature = std::to_string(static_cast<uint64_t>(status.st_size)) + " " +
                                  std::to_string(static_cast<int64_t>(status.st_mtim.tv_sec)) + " " +
                                  std::to_string(static_cast<int64_t>(status.st_mtim.tv_nsec));
    {
        std::ifstream cache(cache_path);
        std::string cached_signature;
        std::string cached_digest;
        if (cache && std::getline(cache, cached_signature) &&
            std::getline(cache, cached_digest) && cached_signature == signature &&
            cached_digest.size() == 64) {
            return cached_digest;
        }
    }
    const std::string digest = sha256_file_hex(path);
    std::ofstream cache(cache_path, std::ios::trunc);
    if (cache) {
        cache << signature << "\n" << digest << "\n";
    }
    return digest;
}

class ByteReader {
public:
    explicit ByteReader(std::string path) : path_(std::move(path)) {
        in_.open(path_, std::ios::binary | std::ios::ate);
        if (!in_) {
            throw ModelFormatError("cannot open GGUF file: " + path_);
        }
        size_ = static_cast<uint64_t>(in_.tellg());
        in_.seekg(0, std::ios::beg);
    }

    uint64_t position() const { return position_; }
    uint64_t size() const { return size_; }
    uint64_t remaining() const { return size_ - position_; }

    void seek(uint64_t position) {
        position_ = position;
        in_.seekg(static_cast<std::streamoff>(position), std::ios::beg);
        if (!in_) {
            throw ModelFormatError("cannot seek in " + path_);
        }
    }

    void read_exact(void * output, size_t size, const std::string & context) {
        if (size > remaining()) {
            throw ModelFormatError(path_ + ": unexpected end of file reading " + std::to_string(size) +
                                   " bytes at offset " + std::to_string(position_) + " (" + context +
                                   ", size " + std::to_string(size_) + ")");
        }
        in_.read(static_cast<char *>(output), static_cast<std::streamsize>(size));
        if (!in_ || static_cast<size_t>(in_.gcount()) != size) {
            throw ModelFormatError(path_ + ": short read at offset " + std::to_string(position_) +
                                   " (" + context + ")");
        }
        position_ += size;
    }

    uint8_t u8() {
        uint8_t value = 0;
        read_exact(&value, 1, "scalar");
        return value;
    }
    uint16_t u16() {
        uint8_t bytes[2];
        read_exact(bytes, 2, "scalar");
        return static_cast<uint16_t>(bytes[0] | (bytes[1] << 8));
    }
    uint32_t u32() {
        uint8_t bytes[4];
        read_exact(bytes, 4, "scalar");
        return static_cast<uint32_t>(bytes[0]) | (static_cast<uint32_t>(bytes[1]) << 8) |
               (static_cast<uint32_t>(bytes[2]) << 16) | (static_cast<uint32_t>(bytes[3]) << 24);
    }
    uint64_t u64() {
        uint8_t bytes[8];
        read_exact(bytes, 8, "scalar");
        uint64_t value = 0;
        for (int index = 0; index < 8; ++index) {
            value |= static_cast<uint64_t>(bytes[index]) << (index * 8);
        }
        return value;
    }
    float f32() {
        const uint32_t bits = u32();
        float value = 0.0f;
        std::memcpy(&value, &bits, sizeof(value));
        return value;
    }
    double f64() {
        const uint64_t bits = u64();
        double value = 0.0;
        std::memcpy(&value, &bits, sizeof(value));
        return value;
    }
    std::string string_value(const std::string & context) {
        const uint64_t length = u64();
        if (length > kMaxStringBytes) {
            throw ModelFormatError(path_ + ": implausible string length " + std::to_string(length) +
                                   " in " + context);
        }
        std::string text(static_cast<size_t>(length), '\0');
        if (length > 0) {
            read_exact(text.data(), static_cast<size_t>(length), context);
        }
        return text;
    }

private:
    std::string path_;
    std::ifstream in_;
    uint64_t size_ = 0;
    uint64_t position_ = 0;
};

MetaValue read_value(ByteReader & reader, MetaType type, const std::string & context, int depth);

MetaValue read_scalar(ByteReader & reader, MetaType type, const std::string & context) {
    MetaValue value;
    value.type = type;
    switch (type) {
    case MetaType::u8: value.unsigned_value = reader.u8(); break;
    case MetaType::i8: value.signed_value = static_cast<int8_t>(reader.u8()); break;
    case MetaType::u16: value.unsigned_value = reader.u16(); break;
    case MetaType::i16: value.signed_value = static_cast<int16_t>(reader.u16()); break;
    case MetaType::u32: value.unsigned_value = reader.u32(); break;
    case MetaType::i32: value.signed_value = static_cast<int32_t>(reader.u32()); break;
    case MetaType::f32: value.float_value = reader.f32(); break;
    case MetaType::boolean: value.boolean_value = reader.u8() != 0; break;
    case MetaType::string: value.string_value = reader.string_value(context); break;
    case MetaType::u64: value.unsigned_value = reader.u64(); break;
    case MetaType::i64: value.signed_value = static_cast<int64_t>(reader.u64()); break;
    case MetaType::f64: value.float_value = reader.f64(); break;
    case MetaType::array:
        throw ModelFormatError("array value requested as scalar in " + context);
    }
    return value;
}

MetaValue read_value(ByteReader & reader, MetaType type, const std::string & context, int depth) {
    if (depth > 4) {
        throw ModelFormatError("nested metadata arrays exceed depth 4 at " + context);
    }
    if (type != MetaType::array) {
        return read_scalar(reader, type, context);
    }
    MetaValue value;
    value.type = MetaType::array;
    const auto item_type_raw = reader.u32();
    if (item_type_raw > static_cast<uint32_t>(MetaType::f64)) {
        throw ModelFormatError("unknown GGUF metadata value type " + std::to_string(item_type_raw) +
                               " at " + context);
    }
    value.array_item_type = static_cast<MetaType>(item_type_raw);
    const uint64_t length = reader.u64();
    if (length > kMaxArrayItems) {
        throw ModelFormatError("implausible array length " + std::to_string(length) + " in " +
                               context);
    }
    value.array_values.reserve(static_cast<size_t>(length));
    for (uint64_t index = 0; index < length; ++index) {
        value.array_values.push_back(
            read_value(reader, value.array_item_type, context, depth + 1));
    }
    return value;
}

const char * type_name(MetaType type) {
    switch (type) {
    case MetaType::u8: return "uint8";
    case MetaType::i8: return "int8";
    case MetaType::u16: return "uint16";
    case MetaType::i16: return "int16";
    case MetaType::u32: return "uint32";
    case MetaType::i32: return "int32";
    case MetaType::f32: return "float32";
    case MetaType::boolean: return "bool";
    case MetaType::string: return "string";
    case MetaType::array: return "array";
    case MetaType::u64: return "uint64";
    case MetaType::i64: return "int64";
    case MetaType::f64: return "float64";
    }
    return "unknown";
}

Json metadata_to_json(const Metadata & metadata, int preview_items, bool compress_arrays) {
    Json out = Json::object();
    for (const auto & entry : metadata) {
        out[entry.first] = metadata_value_to_json(entry.second, preview_items, compress_arrays);
    }
    return out;
}

std::string join_path(const std::string & directory, const std::string & name) {
    if (directory.empty()) {
        return name;
    }
    if (directory.back() == '/') {
        return directory + name;
    }
    return directory + "/" + name;
}

} // namespace

bool MetaValue::is_integer() const {
    return type == MetaType::u8 || type == MetaType::i8 || type == MetaType::u16 ||
           type == MetaType::i16 || type == MetaType::u32 || type == MetaType::i32 ||
           type == MetaType::u64 || type == MetaType::i64;
}

bool MetaValue::is_float() const { return type == MetaType::f32 || type == MetaType::f64; }

int64_t MetaValue::as_int(const std::string & context) const {
    if (type == MetaType::boolean) {
        throw ModelFormatError("metadata " + context + " must be an integer, got boolean");
    }
    if (type == MetaType::u8 || type == MetaType::u16 || type == MetaType::u32 ||
        type == MetaType::u64) {
        if (unsigned_value > static_cast<uint64_t>(INT64_MAX)) {
            throw ModelFormatError("metadata " + context + " exceeds int64 range");
        }
        return static_cast<int64_t>(unsigned_value);
    }
    if (type == MetaType::i8 || type == MetaType::i16 || type == MetaType::i32 ||
        type == MetaType::i64) {
        return signed_value;
    }
    throw ModelFormatError("metadata " + context + " must be an integer, got " + type_name(type));
}

uint64_t MetaValue::as_uint(const std::string & context) const {
    const int64_t value = as_int(context);
    if (value < 0) {
        throw ModelFormatError("metadata " + context + " must be non-negative");
    }
    return static_cast<uint64_t>(value);
}

double MetaValue::as_double(const std::string & context) const {
    if (type == MetaType::boolean) {
        throw ModelFormatError("metadata " + context + " must be a number, got boolean");
    }
    if (is_float()) {
        return float_value;
    }
    return static_cast<double>(as_int(context));
}

const std::string & MetaValue::as_string(const std::string & context) const {
    if (type != MetaType::string) {
        throw ModelFormatError("metadata " + context + " must be a string, got " + type_name(type));
    }
    return string_value;
}

uint64_t TensorInfo::n_elements() const {
    uint64_t total = 1;
    for (uint64_t dim : shape) {
        total *= dim;
    }
    return total;
}

Json TensorInfo::describe() const {
    Json out = Json::object();
    out["name"] = name;
    out["shape"] = json_uint_array(shape);
    out["type"] = type_name;
    out["ggml_type_id"] = static_cast<uint64_t>(ggml_type_id);
    out["offset"] = offset;
    out["absolute_offset"] = absolute_offset;
    out["n_elements"] = n_elements();
    out["nbytes"] = nbytes;
    out["shard_index"] = static_cast<uint64_t>(shard_index);
    out["shard"] = shard_path;
    return out;
}

Json ShardInfo::describe() const {
    Json out = Json::object();
    out["path"] = path;
    out["index"] = static_cast<uint64_t>(index);
    out["size_bytes"] = size_bytes;
    out["sha256"] = sha256 ? Json(*sha256) : Json(nullptr);
    out["data_offset"] = data_offset;
    out["tensor_count"] = tensor_count;
    out["gguf_version"] = static_cast<uint64_t>(gguf_version);
    return out;
}

Json metadata_value_to_json(const MetaValue & value, int preview_items, bool compress_arrays) {
    switch (value.type) {
    case MetaType::u8:
    case MetaType::u16:
    case MetaType::u32:
    case MetaType::u64:
        return Json(value.unsigned_value);
    case MetaType::i8:
    case MetaType::i16:
    case MetaType::i32:
    case MetaType::i64:
        return Json(value.signed_value);
    case MetaType::f32:
    case MetaType::f64:
        if (!std::isfinite(value.float_value)) {
            Json wrapped = Json::object();
            wrapped["__float__"] = format_double(value.float_value);
            return wrapped;
        }
        return Json(value.float_value);
    case MetaType::boolean:
        return Json(value.boolean_value);
    case MetaType::string:
        return Json(value.string_value);
    case MetaType::array: {
        Json array = Json::array();
        const size_t limit =
            compress_arrays ? std::min<size_t>(value.array_values.size(),
                                               static_cast<size_t>(std::max(0, preview_items)))
                            : value.array_values.size();
        for (size_t index = 0; index < limit; ++index) {
            array.push_back(metadata_value_to_json(value.array_values[index], preview_items, false));
        }
        if (!compress_arrays) {
            return array;
        }
        Json summary = Json::object();
        summary["length"] = static_cast<uint64_t>(value.array_values.size());
        summary["sha256"] = Sha256::hex(array.canonical());
        summary["first"] = array;
        summary["truncated"] = value.array_values.size() > limit;
        Json wrapped = Json::object();
        wrapped["__array__"] = summary;
        return wrapped;
    }
    }
    return Json(nullptr);
}

std::vector<std::string> discover_shards(const std::string & path) {
    static const std::regex pattern(R"(^(.+)-(\d{5})-of-(\d{5})\.gguf$)",
                                    std::regex::icase);
    const std::string name = basename_of(path);
    std::smatch match;
    if (!std::regex_match(name, match, pattern)) {
        return {path};
    }
    const int total = std::stoi(match[3].str());
    if (total <= 0) {
        throw ModelFormatError("invalid shard count in " + name);
    }
    const std::string directory = dirname_of(path);
    std::vector<std::string> shards;
    for (int index = 1; index <= total; ++index) {
        char suffix[32];
        std::snprintf(suffix, sizeof(suffix), "-%05d-of-%05d.gguf", index, total);
        const std::string candidate = join_path(directory, match[1].str() + suffix);
        if (!file_exists(candidate)) {
            throw ModelFormatError("missing GGUF shard: " + candidate);
        }
        shards.push_back(candidate);
    }
    return shards;
}

std::string normalize_sha256(const std::string & value) {
    std::string normalized = to_lower(value);
    if (starts_with(normalized, "sha256:")) {
        normalized = normalized.substr(7);
    }
    if (normalized.size() != 64 ||
        normalized.find_first_not_of("0123456789abcdef") != std::string::npos) {
        throw ModelFormatError("invalid SHA-256 value: " + value);
    }
    return normalized;
}

GgufModel::GgufModel(std::string path, std::optional<std::string> expected_sha256,
                     bool compute_sha256)
    : path_(std::move(path)) {
    if (expected_sha256) {
        expected_sha256_ = normalize_sha256(*expected_sha256);
    }
    compute_sha256_ = compute_sha256 || expected_sha256_.has_value();
}

void GgufModel::open() {
    if (opened_) {
        return;
    }
    if (!file_exists(path_)) {
        throw ModelFormatError("model file not found: " + path_);
    }
    if (!ends_with(to_lower(path_), ".gguf")) {
        throw ModelFormatError("model must be a .gguf file: " + path_);
    }
    shard_paths_ = discover_shards(path_);
    for (size_t index = 0; index < shard_paths_.size(); ++index) {
        parse_shard(shard_paths_[index], index);
    }
    mappings_.reserve(shard_paths_.size());
    for (const std::string & shard_path : shard_paths_) {
        mappings_.push_back(std::make_shared<MappedFile>(shard_path));
    }
    if (expected_sha256_) {
        const auto & actual = shards_[0].sha256;
        if (!actual || *actual != *expected_sha256_) {
            throw ModelFormatError("model SHA-256 mismatch: expected " + *expected_sha256_ +
                                   ", got " + (actual ? *actual : std::string("<not computed>")));
        }
    }
    opened_ = true;
}

void GgufModel::parse_shard(const std::string & shard_path, size_t shard_index) {
    ByteReader reader(shard_path);
    char magic[4];
    reader.read_exact(magic, 4, "magic");
    if (std::memcmp(magic, "GGUF", 4) != 0) {
        throw ModelFormatError(shard_path + ": not a GGUF file (bad magic)");
    }
    const uint32_t version = reader.u32();
    if (version != 2 && version != 3) {
        throw ModelFormatError(shard_path + ": unsupported GGUF version " + std::to_string(version) +
                               "; supported versions: [2, 3]");
    }
    const uint64_t tensor_count = reader.u64();
    const uint64_t kv_count = reader.u64();
    if (tensor_count > kMaxTensors) {
        throw ModelFormatError(shard_path + ": implausible tensor count " +
                               std::to_string(tensor_count));
    }
    if (kv_count > 1000000) {
        throw ModelFormatError(shard_path + ": implausible metadata key/value count " +
                               std::to_string(kv_count));
    }

    Metadata metadata;
    for (uint64_t index = 0; index < kv_count; ++index) {
        const std::string key = reader.string_value("metadata key");
        const uint32_t type_raw = reader.u32();
        if (type_raw > static_cast<uint32_t>(MetaType::f64)) {
            throw ModelFormatError(shard_path + ": unknown GGUF metadata value type " +
                                   std::to_string(type_raw) + " for key " + key);
        }
        if (metadata.count(key) != 0) {
            throw ModelFormatError(shard_path + ": duplicate metadata key " + key);
        }
        metadata[key] = read_value(reader, static_cast<MetaType>(type_raw), key, 0);
    }

    struct RawTensor {
        std::string name;
        std::vector<uint64_t> shape;
        uint32_t type_id;
        uint64_t offset;
    };
    std::vector<RawTensor> raw_tensors;
    std::set<std::string> names;
    for (uint64_t index = 0; index < tensor_count; ++index) {
        RawTensor tensor;
        tensor.name = reader.string_value("tensor name");
        if (tensor.name.empty()) {
            throw ModelFormatError(shard_path + ": empty tensor name");
        }
        if (!names.insert(tensor.name).second) {
            throw ModelFormatError(shard_path + ": duplicate tensor name " + tensor.name);
        }
        const uint32_t dimensions = reader.u32();
        if (dimensions < 1 || dimensions > kMaxDims) {
            throw ModelFormatError(shard_path + ": tensor " + tensor.name + " has implausible n_dims=" +
                                   std::to_string(dimensions));
        }
        for (uint32_t dim = 0; dim < dimensions; ++dim) {
            const uint64_t size = reader.u64();
            if (size == 0) {
                throw ModelFormatError(shard_path + ": tensor " + tensor.name +
                                       " has a zero dimension");
            }
            tensor.shape.push_back(size);
        }
        tensor.type_id = reader.u32();
        // Resolving the id also rejects removed ids before shapes are used.
        (void)ggml_type_by_id(tensor.type_id);
        tensor.offset = reader.u64();
        raw_tensors.push_back(std::move(tensor));
    }

    uint64_t alignment = 32;
    const auto alignment_it = metadata.find("general.alignment");
    if (alignment_it != metadata.end()) {
        alignment = alignment_it->second.as_uint("general.alignment");
    }
    if (alignment == 0 || alignment > kMaxAlignment || (alignment & (alignment - 1)) != 0) {
        throw ModelFormatError(shard_path +
                               ": general.alignment must be a power of two in [1, 1048576]");
    }
    const uint64_t data_offset = (reader.position() + alignment - 1) / alignment * alignment;
    if (data_offset > reader.size()) {
        throw ModelFormatError(shard_path + ": tensor data offset " + std::to_string(data_offset) +
                               " is beyond file size " + std::to_string(reader.size()));
    }

    std::vector<std::pair<std::pair<uint64_t, uint64_t>, std::string>> spans;
    std::vector<TensorInfo> shard_tensors;
    for (const auto & raw : raw_tensors) {
        const GgmlType & type = ggml_type_by_id(raw.type_id);
        uint64_t nbytes = 0;
        try {
            nbytes = tensor_bytes_for(type, raw.shape);
        } catch (const ModelFormatError & error) {
            throw ModelFormatError(shard_path + ": tensor " + raw.name + ": " + error.what());
        }
        if (raw.offset % alignment != 0) {
            throw ModelFormatError(shard_path + ": tensor " + raw.name + " offset " +
                                   std::to_string(raw.offset) + " is not aligned to " +
                                   std::to_string(alignment));
        }
        const uint64_t absolute = data_offset + raw.offset;
        if (absolute + nbytes > reader.size()) {
            throw ModelFormatError(shard_path + ": tensor " + raw.name + " range [" +
                                   std::to_string(absolute) + ", " +
                                   std::to_string(absolute + nbytes) + ") exceeds shard size " +
                                   std::to_string(reader.size()));
        }
        spans.push_back({{raw.offset, raw.offset + nbytes}, raw.name});
        TensorInfo info;
        info.name = raw.name;
        info.shape = raw.shape;
        info.ggml_type_id = type.id;
        info.type_name = type.name;
        info.offset = raw.offset;
        info.nbytes = nbytes;
        info.shard_index = shard_index;
        info.shard_path = shard_path;
        info.absolute_offset = absolute;
        shard_tensors.push_back(std::move(info));
    }
    std::sort(spans.begin(), spans.end());
    for (size_t index = 1; index < spans.size(); ++index) {
        if (spans[index - 1].first.second > spans[index].first.first) {
            throw ModelFormatError(shard_path + ": tensor data spans overlap: " +
                                   spans[index - 1].second + " and " + spans[index].second);
        }
    }

    std::optional<std::string> digest;
    if (compute_sha256_) {
        digest = sha256_file_cached(shard_path);
    }

    if (shard_index == 0) {
        metadata_ = metadata;
        version_ = version;
        alignment_ = alignment;
        data_offset_ = data_offset;
        metadata_kv_count_ = static_cast<size_t>(kv_count);
        expected_tensor_count_ = tensor_count;
    } else {
        if (metadata_to_json(metadata, 0, false).canonical() !=
            metadata_to_json(metadata_, 0, false).canonical()) {
            throw ModelFormatError(shard_path +
                                   ": split GGUF metadata differs from the first shard; refusing to merge");
        }
        if (alignment != alignment_) {
            throw ModelFormatError(shard_path + ": alignment " + std::to_string(alignment) +
                                   " differs from first shard " + std::to_string(alignment_));
        }
    }

    for (const auto & tensor : shard_tensors) {
        if (tensor_index_.count(tensor.name) != 0) {
            throw ModelFormatError("duplicate tensor name across shards: " + tensor.name);
        }
        tensor_index_[tensor.name] = tensors_.size();
        tensors_.push_back(tensor);
    }

    ShardInfo shard;
    shard.path = shard_path;
    shard.index = shard_index;
    shard.size_bytes = reader.size();
    shard.sha256 = digest;
    shard.data_offset = data_offset;
    shard.tensor_count = tensor_count;
    shard.gguf_version = version;
    shards_.push_back(std::move(shard));

    if (shard_index == 0 && shard_paths_.size() == 1 && tensors_.size() != expected_tensor_count_) {
        throw ModelFormatError(path_ + ": header declares " + std::to_string(expected_tensor_count_) +
                               " tensors but " + std::to_string(tensors_.size()) +
                               " descriptors were read");
    }
}

const Metadata & GgufModel::metadata() const {
    if (!opened_) {
        throw ModelFormatError("model is not open");
    }
    return metadata_;
}

const std::vector<TensorInfo> & GgufModel::tensors() const { return tensors_; }
const std::vector<ShardInfo> & GgufModel::shards() const { return shards_; }

const TensorInfo & GgufModel::tensor(const std::string & name) const {
    const auto position = tensor_index_.find(name);
    if (position == tensor_index_.end()) {
        throw ModelFormatError("tensor not found: " + name);
    }
    return tensors_[position->second];
}

bool GgufModel::has_tensor(const std::string & name) const {
    return tensor_index_.count(name) != 0;
}

std::shared_ptr<const MappedFile> GgufModel::shard_mapping(size_t shard_index) const {
    if (shard_index >= mappings_.size()) {
        return nullptr;
    }
    return mappings_[shard_index];
}

TensorView GgufModel::tensor_view(const std::string & name) const {
    const TensorInfo & info = tensor(name);
    TensorView view;
    if (info.shard_index >= mappings_.size()) {
        return view;
    }
    const std::shared_ptr<MappedFile> & mapping = mappings_[info.shard_index];
    if (!mapping || !mapping->valid()) {
        return view;
    }
    if (info.absolute_offset > mapping->size() ||
        info.nbytes > mapping->size() - info.absolute_offset) {
        return view;
    }
    view.data = mapping->data() + info.absolute_offset;
    view.size = info.nbytes;
    view.owner = mapping;
    return view;
}

void GgufModel::drop_mapping_pages() const {
    for (const std::shared_ptr<MappedFile> & mapping : mappings_) {
        if (mapping) {
            mapping->drop_pages();
        }
    }
}

void GgufModel::drop_tensor_pages(const std::string & name) const {
    const TensorInfo & info = tensor(name);
    if (info.shard_index >= mappings_.size()) {
        return;
    }
    const std::shared_ptr<MappedFile> & mapping = mappings_[info.shard_index];
    if (mapping) {
        mapping->drop_range(info.absolute_offset, info.nbytes);
    }
}

std::vector<uint8_t> GgufModel::tensor_bytes(const std::string & name) const {
    const TensorInfo & info = tensor(name);
    const TensorView view = tensor_view(name);
    if (view.valid()) {
        return std::vector<uint8_t>(view.data, view.data + view.size);
    }
    std::ifstream in(info.shard_path, std::ios::binary);
    if (!in) {
        throw ModelFormatError("cannot open tensor shard " + info.shard_path);
    }
    in.seekg(static_cast<std::streamoff>(info.absolute_offset), std::ios::beg);
    std::vector<uint8_t> data(static_cast<size_t>(info.nbytes));
    if (info.nbytes > 0) {
        in.read(reinterpret_cast<char *>(data.data()), static_cast<std::streamsize>(info.nbytes));
        if (!in) {
            throw ModelFormatError("short read for tensor " + name + " at offset " +
                                   std::to_string(info.absolute_offset));
        }
    }
    return data;
}

std::optional<std::string> GgufModel::architecture() const {
    const auto position = metadata_.find("general.architecture");
    if (position == metadata_.end()) {
        return std::nullopt;
    }
    return position->second.as_string("general.architecture");
}

std::map<std::string, int64_t> GgufModel::tensor_types() const {
    std::vector<std::string> names;
    names.reserve(tensors_.size());
    for (const auto & tensor : tensors_) {
        names.push_back(tensor.type_name);
    }
    return summarize_type_counts(names);
}

uint64_t GgufModel::tensor_bytes_total() const {
    uint64_t total = 0;
    for (const auto & tensor : tensors_) {
        total += tensor.nbytes;
    }
    return total;
}

uint64_t GgufModel::size_bytes() const {
    uint64_t total = 0;
    for (const auto & shard : shards_) {
        total += shard.size_bytes;
    }
    return total;
}

Json GgufModel::metadata_json(int preview_items) const {
    Json out = Json::object();
    for (const auto & entry : metadata_) {
        out[entry.first] = metadata_value_to_json(entry.second, preview_items, true);
    }
    return out;
}

std::string GgufModel::metadata_digest() const {
    return Sha256::hex(metadata_to_json(metadata_, 0, false).canonical());
}

Json GgufModel::manifest(bool include_tensors, bool include_metadata_preview,
                         int metadata_preview_items) const {
    Json shard_array = Json::array();
    Json artifact_payload = Json::array();
    for (const auto & shard : shards_) {
        shard_array.push_back(shard.describe());
        Json artifact = Json::object();
        artifact["path"] = shard.path;
        artifact["size_bytes"] = shard.size_bytes;
        artifact["sha256"] = shard.sha256 ? Json(*shard.sha256) : Json(nullptr);
        artifact_payload.push_back(artifact);
    }

    Json model = Json::object();
    model["model_path"] = path_;
    model["primary_shard"] = shard_paths_.empty() ? path_ : shard_paths_[0];
    model["split_shards"] = shard_paths_.size() > 1;
    model["shards"] = shard_array;
    model["model_sha256"] = shards_.empty() || !shards_[0].sha256 ? Json(nullptr)
                                                                  : Json(*shards_[0].sha256);
    model["artifact_hash"] = "sha256:" + Sha256::hex(artifact_payload.canonical());
    model["gguf_version"] = static_cast<uint64_t>(version_);
    model["metadata_kv_count"] = static_cast<uint64_t>(metadata_kv_count_);
    model["metadata_sha256"] = metadata_digest();
    model["alignment"] = alignment_;
    model["data_offset"] = data_offset_;
    model["tensor_count"] = static_cast<uint64_t>(tensors_.size());
    Json type_counts = Json::object();
    for (const auto & entry : tensor_types()) {
        type_counts[entry.first] = entry.second;
    }
    model["tensor_types"] = type_counts;
    model["tensor_bytes_total"] = tensor_bytes_total();
    model["architecture"] = architecture() ? Json(*architecture()) : Json(nullptr);
    model["size_bytes"] = size_bytes();
    if (include_metadata_preview) {
        model["metadata"] = metadata_json(metadata_preview_items);
    }
    if (include_tensors) {
        Json tensor_array = Json::array();
        for (const auto & tensor : tensors_) {
            tensor_array.push_back(tensor.describe());
        }
        model["tensors"] = tensor_array;
    }

    Json document = Json::object();
    document["schema_version"] = "intelhd-engine-evidence/1";
    document["kind"] = "model_manifest";
    document["created_at"] = utc_now_iso();
    document["model"] = model;
    Json checks = Json::object();
    checks["container"] = "pass";
    checks["tensor_headers"] = "pass";
    checks["tensor_ranges"] = "pass";
    checks["sha256"] = expected_sha256_ ? "verified"
                                       : (compute_sha256_ ? "computed" : "not_computed");
    document["checks"] = checks;
    return document;
}

} // namespace ih
