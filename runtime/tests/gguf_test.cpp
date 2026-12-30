#include "bytespec/gguf.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>
#include <unistd.h>

namespace {
using Buffer = std::vector<std::byte>;

void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

void integer(Buffer& b, std::uint64_t v, std::size_t width) {
    for (std::size_t i=0; i<width; ++i)
        b.push_back(static_cast<std::byte>((v >> (8*i)) & 255));
}

void string(Buffer& b, std::string_view s) {
    integer(b, s.size(), 8);
    for (char c : s) b.push_back(static_cast<std::byte>(static_cast<unsigned char>(c)));
}

struct Entry {
    std::string_view name;
    std::uint64_t width, rows;
    std::uint32_t kind;
    std::uint64_t offset;
};

Buffer fixture(std::array<Entry,2> entries = {{{"embedding", 128, 2, 66, 0},
                                                {"head", 128, 1, 68, 192}}},
               std::uint32_t alignment=32, bool duplicate=false,
               std::uint32_t string_array_kind=8) {
    Buffer b;
    integer(b, 0x46554747, 4);
    integer(b, 3, 4);
    integer(b, entries.size(), 8);
    integer(b, 4, 8);
    string(b,"general.architecture"); integer(b,8,4); string(b,"qwen4exp");
    string(b,"general.alignment"); integer(b,4,4); integer(b,alignment,4);
    string(b,"tokenizer.ggml.tokens"); integer(b,9,4);
    integer(b,string_array_kind,4); integer(b,2,8);
    string(b,"alpha"); string(b,"beta");
    string(b,duplicate?"general.architecture":"test.scalars"); integer(b,9,4);
    integer(b,4,4); integer(b,4,8);
    for (unsigned i=0; i<4; ++i) integer(b,i,4);
    for (const auto& e : entries) {
        string(b,e.name); integer(b,2,4);
        integer(b,e.width,8); integer(b,e.rows,8);
        integer(b,e.kind,4); integer(b,e.offset,8);
    }
    const auto padding = (32-b.size()%32)%32;
    b.resize(b.size()+padding);
    for (std::size_t i=0; i<320; ++i)
        b.push_back(static_cast<std::byte>(i%256));
    return b;
}

template<typename Callable> void rejected(Callable&& fn) {
    try {
        fn();
    } catch (const std::exception&) {
        return;
    }
    throw std::runtime_error("Expected rejection");
}

void test_directory() {
    const auto raw=fixture();
    const auto d=bytespec::Directory::parse(raw);
    require(d.architecture=="qwen4exp" && d.alignment==32, "metadata");
    require(d.tensors.size()==2 && d.data_offset%32==0, "tensor count/alignment");
    const auto& t=d.at("embedding");
    require(t.shape==std::vector<std::uint64_t>{128,2}, "tensor shape");
    require(t.bytes==160 && t.offset==d.data_offset && t.layout.name=="U27_1", "embedding geometry");
    const auto& head=d.at("head");
    require(head.bytes==108 && head.offset==d.data_offset+192, "head geometry");
    rejected([&]{ (void)d.at("missing"); });
    for (std::size_t i=0; i<raw.size()-20; ++i) {
        rejected([&]{ (void)bytespec::Directory::parse(std::span(raw).first(i)); });
    }
    rejected([&]{ (void)bytespec::Directory::parse(fixture({{{"a",128,1,66,0},{"b",128,1,68,32}}})); });
    rejected([&]{ (void)bytespec::Directory::parse(fixture({{{"a",128,1,66,0},{"a",128,1,68,192}}})); });
    rejected([&]{ (void)bytespec::Directory::parse(fixture({{{"a",127,1,66,0},{"b",128,1,68,192}}})); });
    rejected([&]{ (void)bytespec::Directory::parse(fixture({{{"a",128,0,66,0},{"b",128,1,68,192}}})); });
    rejected([&]{ (void)bytespec::Directory::parse(fixture({{{"a",128,1,999,0},{"b",128,1,68,192}}})); });
    rejected([&]{ (void)bytespec::Directory::parse(fixture({{{"a",128,std::numeric_limits<std::uint64_t>::max(),66,0},{"b",128,1,68,192}}})); });
    rejected([&]{ (void)bytespec::Directory::parse(fixture({{{"a",128,1,66,std::numeric_limits<std::uint64_t>::max()-31},{"b",128,1,68,192}}})); });
    rejected([&]{ (void)bytespec::Directory::parse(fixture({{{"a",128,1,66,1},{"b",128,1,68,192}}})); });
    rejected([&]{ (void)bytespec::Directory::parse(fixture({{{"bad\nname",128,1,66,0},{"b",128,1,68,192}}})); });
    const std::array<Entry,2> entries={{{"a",128,1,66,0},{"b",128,1,68,192}}};
    rejected([&]{ (void)bytespec::Directory::parse(fixture(entries,3)); });
    rejected([&]{ (void)bytespec::Directory::parse(fixture(entries,32,true)); });
    rejected([&]{ (void)bytespec::Directory::parse(fixture(entries,32,false,9)); });
    require(bytespec::quant_layout(63).bytes==28 && bytespec::quant_layout(67).elements==512
            && bytespec::quant_layout(69).bytes==30 && bytespec::quant_layout(8).bytes==34,
            "pinned quant geometries");
}

void test_mapping() {
    const auto raw=fixture();
    auto path=std::filesystem::temp_directory_path()/"bytespec-gguf-XXXXXX";
    auto name=path.string();
    const int fd=::mkstemp(name.data());
    if (fd<0) throw std::runtime_error("mkstemp failed");
    ::close(fd);
    path=name;
    struct Remove {
        std::filesystem::path path;
        ~Remove(){ std::error_code ec; std::filesystem::remove(path,ec); }
    } cleanup{path};
    {
        std::ofstream f(path,std::ios::binary | std::ios::trunc);
        f.write(reinterpret_cast<const char*>(raw.data()),static_cast<std::streamsize>(raw.size()));
        require(bool(f),"write fixture");
    }
    bytespec::ModelFile model(path);
    const auto tensor=model.tensor("head");
    require(tensor.size()==108,"mapped length");
    require(std::equal(tensor.begin(),tensor.end(),raw.begin()+static_cast<std::ptrdiff_t>(
                model.directory().at("head").offset)), "mapped slice");
    rejected([&]{ (void)model.tensor("unknown"); });
    rejected([&]{ bytespec::ModelFile bad(path.parent_path()); });
}

} // namespace

int main() {
    try {
        test_directory();
        test_mapping();
        std::cout << "Native GGUF controls passed\n";
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
