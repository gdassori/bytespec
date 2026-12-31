#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <vector>

namespace bytespec {

struct QuantLayout {
    std::uint32_t id;
    std::string_view name;
    std::uint32_t elements;
    std::uint32_t bytes;
};

// GGUF storage geometry, not a claim that an inference kernel exists.
QuantLayout quant_layout(std::uint32_t id);

struct Tensor {
    std::string name;
    std::vector<std::uint64_t> shape;
    QuantLayout layout;
    std::uint64_t offset; // Absolute file offset.
    std::uint64_t bytes;
};

struct MetadataEntry {
    std::string name;
    std::uint32_t type;
    std::uint64_t offset; // Absolute offset of encoded metadata value.
    std::uint64_t bytes;
};

struct Directory {
    std::string architecture;
    std::uint32_t alignment;
    std::uint64_t data_offset;
    std::vector<Tensor> tensors;
    std::vector<MetadataEntry> metadata;

    // Inspects only the directory and checks every declared tensor range.
    // The input span must describe the entire file.
    static Directory parse(std::span<const std::byte> file, bool table_shard=false);
    const Tensor& at(std::string_view name) const;
    const MetadataEntry& field(std::string_view name) const;
};

// Linux read-only mapping. The underlying regular file must remain immutable
// for the lifetime of this object; callers own checkpoint provenance and locking.
struct ProjectionBasis;
class ModelFile {
public:
    explicit ModelFile(const std::filesystem::path& path, bool table_shard=false);
    ~ModelFile();
    ModelFile(const ModelFile&) = delete;
    ModelFile& operator=(const ModelFile&) = delete;
    ModelFile(ModelFile&&) = delete;
    ModelFile& operator=(ModelFile&&) = delete;

    const Directory& directory() const noexcept { return directory_; }
    // The returned view is valid only while the ModelFile remains alive.
    std::span<const std::byte> tensor(std::string_view name) const;
    std::span<const std::byte> metadata_value(std::string_view name) const;
    // Reject either direction of a PRISM transform on the selected weight.
    void require_unrotated(std::string_view name) const;

    const ProjectionBasis& basis() const;

private:
    mutable std::once_flag basis_once_;
    mutable std::shared_ptr<const ProjectionBasis> basis_;
    const std::byte* mapping_ = nullptr;
    std::size_t size_ = 0;
    Directory directory_{};
};

} // namespace bytespec
