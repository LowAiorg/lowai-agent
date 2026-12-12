#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace ih {

std::string utc_now_iso();
int64_t monotonic_ns();
std::string format_double(double value);

std::string read_file_binary(const std::string & path);
std::string read_file_text(const std::string & path);
std::vector<unsigned char> read_file_bytes(const std::string & path);

// Atomic replace: write to a sibling temporary file, fsync and rename. Evidence
// is never left half-written after a crash.
void atomic_write_text(const std::string & path, const std::string & text);
void atomic_write_binary(const std::string & path, const void * data, size_t size);

std::string dirname_of(const std::string & path);
std::string basename_of(const std::string & path);
bool file_exists(const std::string & path);
bool is_directory(const std::string & path);
void make_directories(const std::string & path);
std::string home_expand(const std::string & path);

std::string to_lower(std::string value);
bool starts_with(const std::string & value, const std::string & prefix);
bool ends_with(const std::string & value, const std::string & suffix);
std::vector<std::string> split(const std::string & value, char separator, bool keep_empty = false);
std::string join(const std::vector<std::string> & values, const std::string & separator);

bool parse_i64(const std::string & text, int64_t & out);
bool parse_u64(const std::string & text, uint64_t & out);
bool parse_double(const std::string & text, double & out);

std::string quote_for_log(const std::string & text);

// UTF-8 helpers used by the tokenizer.
void utf8_append(std::string & out, char32_t codepoint);
std::string utf8_from_codepoints(const std::vector<char32_t> & cps, size_t begin, size_t end);
std::vector<char32_t> utf8_decode(const std::string & text);

class JsonWriter; // forward for canonical hashing helpers

} // namespace ih
