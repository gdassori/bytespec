#include "bytespec/gguf.hpp"

#include <algorithm>
#include <array>
#include <cerrno>
#include <limits>
#include <stdexcept>
#include <system_error>
#include <unordered_set>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace bytespec {
namespace {

constexpr std::array layouts{
    QuantLayout{0,"F32",1,4}, QuantLayout{1,"F16",1,2},
    QuantLayout{2,"Q4_0",32,18}, QuantLayout{3,"Q4_1",32,20},
    QuantLayout{6,"Q5_0",32,22}, QuantLayout{7,"Q5_1",32,24},
    QuantLayout{8,"Q8_0",32,34}, QuantLayout{9,"Q8_1",32,36},
    QuantLayout{10,"Q2_K",256,84}, QuantLayout{11,"Q3_K",256,110},
    QuantLayout{12,"Q4_K",256,144}, QuantLayout{13,"Q5_K",256,176},
    QuantLayout{14,"Q6_K",256,210}, QuantLayout{15,"Q8_K",256,292},
    QuantLayout{16,"IQ2_XXS",256,66}, QuantLayout{17,"IQ2_XS",256,74},
    QuantLayout{18,"IQ3_XXS",256,98}, QuantLayout{19,"IQ1_S",256,50},
    QuantLayout{20,"IQ4_NL",32,18}, QuantLayout{21,"IQ3_S",256,110},
    QuantLayout{22,"IQ2_S",256,82}, QuantLayout{23,"IQ4_XS",256,136},
    QuantLayout{24,"I8",1,1}, QuantLayout{25,"I16",1,2},
    QuantLayout{26,"I32",1,4}, QuantLayout{27,"I64",1,8},
    QuantLayout{28,"F64",1,8}, QuantLayout{29,"IQ1_M",256,56},
    QuantLayout{30,"BF16",1,2}, QuantLayout{34,"TQ1_0",256,54},
    QuantLayout{35,"TQ2_0",256,66}, QuantLayout{39,"MXFP4",32,17},
    QuantLayout{40,"NVFP4",64,36}, QuantLayout{41,"Q1_0",128,18},
    QuantLayout{42,"Q2_0",64,18}, QuantLayout{43,"F8_E4M3",1,1},
    QuantLayout{60,"P5_0",64,24}, QuantLayout{63,"T3_1",128,28},
    QuantLayout{64,"P5_1",128,40}, QuantLayout{65,"U9_1",128,54},
    QuantLayout{66,"U27_1",128,80}, QuantLayout{67,"T3_2",512,108},
    QuantLayout{68,"U81_1",128,108}, QuantLayout{69,"T3_3",128,30},
};

constexpr std::size_t max_header = 128U * 1024U * 1024U;
constexpr std::uint64_t max_string = 16U * 1024U * 1024U;
constexpr std::uint64_t max_keys = 20000;
constexpr std::uint64_t max_array = 2000000;

[[noreturn]] void invalid(const char* message) {
    throw std::runtime_error(message);
}

std::uint64_t add(std::uint64_t a, std::uint64_t b) {
    if (b > std::numeric_limits<std::uint64_t>::max()-a) invalid("GGUF offset overflow");
    return a+b;
}

std::uint64_t multiply(std::uint64_t a, std::uint64_t b) {
    if (b && a > std::numeric_limits<std::uint64_t>::max()/b) invalid("GGUF size overflow");
    return a*b;
}

class Reader {
public:
    explicit Reader(std::span<const std::byte> file)
        : data_(file.first(std::min(file.size(), max_header))) {}

    std::span<const std::byte> take(std::uint64_t bytes) {
        if (bytes > data_.size()-position_) invalid("Truncated or oversized GGUF directory");
        auto n = static_cast<std::size_t>(bytes);
        auto part = data_.subspan(position_, n);
        position_ += n;
        return part;
    }

    std::uint64_t integer(std::size_t bytes) {
        auto part = take(bytes);
        std::uint64_t value = 0;
        for (std::size_t i=0; i<bytes; ++i) {
            value |= std::uint64_t(std::to_integer<unsigned char>(part[i])) << (8*i);
        }
        return value;
    }

    std::string_view string(std::uint64_t cap = max_string) {
        const auto size = integer(8);
        if (size > cap) invalid("GGUF string exceeds bounds");
        auto bytes = take(size);
        return {reinterpret_cast<const char*>(bytes.data()), bytes.size()};
    }

    void skip_value(std::uint32_t kind) {
        if (kind == 8) { (void) string(); return; }
        const auto width = scalar_width(kind);
        if (width) { (void) take(width); return; }
        if (kind != 9) invalid("Unknown GGUF metadata type");
        const auto element = static_cast<std::uint32_t>(integer(4));
        const auto count = integer(8);
        if (count > max_array) invalid("GGUF array exceeds bounds");
        if (element == 8) {
            for (std::uint64_t i=0; i<count; ++i) (void) string();
        } else {
            const auto size = scalar_width(element);
            if (!size) invalid("Unsupported GGUF array element type");
            (void) take(multiply(count, size));
        }
    }

    std::size_t position() const noexcept { return position_; }

private:
    static std::uint64_t scalar_width(std::uint32_t kind) {
        switch (kind) {
        case 0: case 1: case 7: return 1;
        case 2: case 3: return 2;
        case 4: case 5: case 6: return 4;
        case 10: case 11: case 12: return 8;
        default: return 0;
        }
    }
    std::span<const std::byte> data_;
    std::size_t position_ = 0;
};

std::string identifier(Reader& reader) {
    auto value = reader.string(4096);
    if (value.empty() || std::any_of(value.begin(), value.end(), [](char c) {
            const auto byte = static_cast<unsigned char>(c);
            return byte < 32 || byte == 127;
        }))
        invalid("Invalid GGUF identifier");
    return std::string(value);
}

} // namespace

QuantLayout quant_layout(std::uint32_t id) {
    const auto it = std::find_if(layouts.begin(), layouts.end(), [id](auto x){ return x.id == id; });
    if (it == layouts.end()) invalid("Unsupported GGUF tensor type");
    return *it;
}

Directory Directory::parse(std::span<const std::byte> file, bool table_shard) {
    Reader r(file);
    if (r.integer(4) != 0x46554747 || r.integer(4) != 3)
        invalid("Expected little-endian GGUF v3");
    const auto nt = r.integer(8);
    const auto nf = r.integer(8);
    if (!nt || nt > max_keys || nf > max_keys) invalid("Invalid GGUF directory counts");
    Directory result{"", 32, 0, {}, {}};
    result.metadata.reserve(static_cast<std::size_t>(nf));
    std::unordered_set<std::string> keys;
    for (std::uint64_t i=0; i<nf; ++i) {
        auto name = identifier(r);
        if (!keys.insert(name).second) invalid("Duplicate GGUF metadata key");
        auto type = static_cast<std::uint32_t>(r.integer(4));
        const auto value_start=r.position();
        if (name == "general.architecture") {
            if (type != 8) invalid("Invalid architecture metadata type");
            result.architecture = identifier(r);
        } else if (name == "general.alignment") {
            if (type != 4) invalid("Invalid alignment metadata type");
            result.alignment = static_cast<std::uint32_t>(r.integer(4));
            const auto a = result.alignment;
            if (!a || a > 4096 || (a & (a-1))) invalid("Invalid GGUF alignment");
        } else {
            r.skip_value(type);
        }
        result.metadata.push_back({std::move(name),type,value_start,r.position()-value_start});
    }
    if (result.architecture.empty() && !table_shard) invalid("Missing GGUF architecture");
    result.tensors.reserve(static_cast<std::size_t>(nt));
    std::unordered_set<std::string> names;
    for (std::uint64_t i=0; i<nt; ++i) {
        auto name = identifier(r);
        if (!names.insert(name).second) invalid("Duplicate GGUF tensor name");
        const auto rank = r.integer(4);
        if (!rank || rank > 4) invalid("Invalid tensor rank");
        std::vector<std::uint64_t> shape;
        for (std::uint64_t j=0; j<rank; ++j) {
            const auto dim = r.integer(8);
            if (!dim) invalid("Empty tensor dimension");
            shape.push_back(dim);
        }
        const auto layout = quant_layout(static_cast<std::uint32_t>(r.integer(4)));
        const auto offset = r.integer(8);
        if (shape.front()%layout.elements || offset%result.alignment)
            invalid("Misaligned tensor row or offset");
        auto bytes = multiply(shape.front()/layout.elements, layout.bytes);
        for (std::size_t j=1; j<shape.size(); ++j) bytes = multiply(bytes, shape[j]);
        result.tensors.push_back({std::move(name), std::move(shape), layout, offset, bytes});
    }
    const auto a = std::uint64_t(result.alignment);
    result.data_offset = add(r.position(), a-1) & ~(a-1);
    if (result.data_offset > file.size()) invalid("Truncated GGUF padding");
    std::vector<std::pair<std::uint64_t,std::uint64_t>> ranges;
    ranges.reserve(result.tensors.size());
    for (auto& tensor : result.tensors) {
        tensor.offset = add(result.data_offset, tensor.offset);
        const auto end = add(tensor.offset, tensor.bytes);
        if (end > file.size()) invalid("Truncated GGUF tensor");
        ranges.emplace_back(tensor.offset,end);
    }
    std::sort(ranges.begin(), ranges.end());
    for (std::size_t i=1; i<ranges.size(); ++i)
        if (ranges[i].first < ranges[i-1].second) invalid("Overlapping GGUF tensors");
    return result;
}

const Tensor& Directory::at(std::string_view name) const {
    const auto it = std::find_if(tensors.begin(), tensors.end(), [name](const Tensor& t){ return t.name == name; });
    if (it == tensors.end()) throw std::out_of_range("Unknown tensor: " + std::string(name));
    return *it;
}

const MetadataEntry& Directory::field(std::string_view name) const {
    const auto it=std::find_if(metadata.begin(),metadata.end(),[name](const MetadataEntry& entry){
        return entry.name==name;
    });
    if (it==metadata.end()) throw std::out_of_range("Unknown GGUF metadata: "+std::string(name));
    return *it;
}


ModelFile::ModelFile(const std::filesystem::path& path, bool table_shard) {
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK);
    if (fd < 0) throw std::system_error(errno, std::generic_category(), "open GGUF");
    struct stat info{};
    if (::fstat(fd,&info) < 0) {
        const int error = errno;
        ::close(fd);
        throw std::system_error(error, std::generic_category(), "stat GGUF");
    }
    if (!S_ISREG(info.st_mode) || info.st_size <= 0 ||
        static_cast<std::uintmax_t>(info.st_size) > std::numeric_limits<std::size_t>::max()) {
        ::close(fd);
        invalid("Expected a nonempty regular GGUF file");
    }
    size_ = static_cast<std::size_t>(info.st_size);
    auto p = ::mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd, 0);
    const int error = errno;
    ::close(fd);
    if (p == MAP_FAILED) throw std::system_error(error, std::generic_category(), "mmap GGUF");
    mapping_ = static_cast<const std::byte*>(p);
    try {
        directory_ = Directory::parse({mapping_, size_}, table_shard);
        if (table_shard && ((!directory_.architecture.empty() && directory_.architecture!="qwen4exp") ||
            directory_.tensors.size()!=1 || directory_.tensors.front().name!="per_layer_token_embd.weight"))
            invalid("Expected the isolated Qwen4 PLE table shard");
        if (table_shard) {
            for (auto key : {"split.no", "split.count"}) {
                const auto v=metadata_value(key);
                const auto expected=std::string_view(key)=="split.no" ? 1 : 2;
                if(directory_.field(key).type!=2 || v.size()!=2 || std::to_integer<int>(v[0])!=expected ||
                   v[1]!=std::byte{0}) invalid("Invalid Qwen4 split identity");
            }
        }
    } catch (...) {
        ::munmap(p, size_);
        mapping_ = nullptr;
        throw;
    }
}

ModelFile::~ModelFile() {
    if (mapping_) ::munmap(const_cast<std::byte*>(mapping_), size_);
}

std::span<const std::byte> ModelFile::tensor(std::string_view name) const {
    const auto& t = directory_.at(name);
    return {mapping_+static_cast<std::size_t>(t.offset), static_cast<std::size_t>(t.bytes)};
}

std::span<const std::byte> ModelFile::metadata_value(std::string_view name) const {
    const auto& entry=directory_.field(name);
    return {mapping_+static_cast<std::size_t>(entry.offset),static_cast<std::size_t>(entry.bytes)};
}

void ModelFile::require_unrotated(std::string_view name) const {
    for (const auto key : {"prism.hadamard.weight_names", "prism.hadamard.inverse_weight_names"}) {
        const auto& fields = directory_.metadata;
        const auto it = std::find_if(fields.begin(), fields.end(),
                                     [key](const auto& field) { return field.name == key; });
        if (it == fields.end()) continue;
        const auto data = metadata_value(key);
        Reader reader(data);
        if (it->type != 9 || reader.integer(4) != 8) invalid("Invalid rotation name array");
        const auto count = reader.integer(8);
        if (count > 1000000) invalid("Oversized rotation name array");
        for (std::uint64_t i = 0; i < count; ++i) {
            if (reader.string() == name)
                throw std::runtime_error("Unsupported rotated weight: " + std::string(name));
        }
        if (reader.position() != data.size()) invalid("Invalid rotation metadata size");
    }
}

} // namespace bytespec
