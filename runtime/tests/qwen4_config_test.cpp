#include "bytespec/qwen4_config.hpp"

#include <bit>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <vector>
#include <unistd.h>

namespace {
using Buffer=std::vector<std::byte>;

void integer(Buffer& b,std::uint64_t v,std::size_t width) {
    for(std::size_t i=0;i<width;++i) b.push_back(static_cast<std::byte>((v>>(8*i))&255));
}
void text(Buffer& b,std::string_view s) {
    integer(b,s.size(),8);
    for(char c:s) b.push_back(static_cast<std::byte>(static_cast<unsigned char>(c)));
}
void require(bool good,const char* message) {
    if(!good) throw std::runtime_error(message);
}
Buffer fixture(bool mtp_only,bool bad,bool signed_arrays,bool negative,unsigned fault) {
    Buffer fields;
    std::uint64_t count=0;
    auto name=[&](std::string_view suffix,unsigned kind) {
        ++count;text(fields,"qwen4exp."+std::string(suffix));integer(fields,kind,4);
    };
    auto u32=[&](std::string_view k,unsigned v) {name(k,4);integer(fields,v,4);};
    auto f32=[&](std::string_view k,float v){name(k,6);integer(fields,std::bit_cast<std::uint32_t>(v),4);};
    auto array=[&](std::string_view k,const std::vector<unsigned>& v,bool boolean=false){
        name(k,9);integer(fields,boolean?7:(signed_arrays?5:4),4);integer(fields,v.size(),8);
        for(auto i:v) integer(fields,i,boolean?1:4);
    };
    ++count;text(fields,"general.architecture");integer(fields,8,4);text(fields,"qwen4exp");
    u32("block_count",41);u32("nextn_predict_layers",1);u32("context_length",1048576);
    u32("embedding_length",2048);u32("attention.head_count",16);u32("attention.head_count_kv",2);
    u32("attention.key_length",256);u32("attention.value_length",256);u32("rope.dimension_count",64);
    u32("hyper_connection.count",fault==1?1:4);u32("hyper_connection.low_rank",256);
    u32("expert_count",256);u32("expert_used_count",bad?257:8);
    u32("expert_feed_forward_length",512);u32("expert_shared_feed_forward_length",512);
    u32("attention.indexer.head_count",4);u32("attention.indexer.key_length",128);
    u32("attention.indexer.top_k",fault==4?2047:2048);
    u32("ssm.conv_kernel",4);u32("ssm.state_size",128);u32("ssm.group_count",16);
    u32("ssm.time_step_rank",32);u32("ssm.inner_size",4096);
    f32("attention.layer_norm_rms_epsilon",1e-6F);f32("rope.freq_base",10000000.0F);
    array("rope.dimension_sections",{11,11,10,negative?0xffffffffU:0U});
    std::vector<unsigned> recurrent(41),ratios(41);
    for(unsigned i=0;i<40;++i) {
        recurrent[i]=i%4!=3;
        ratios[i]=recurrent[i]?0:4;
    }
    ratios[40]=4;
    if(fault==3) ratios[3]=8;
    array("attention.recurrent_layers",recurrent,true);array("attention.compress_ratios",ratios);
    if(!mtp_only) {
        u32("embedding_length_per_layer_input",128);
        array("ple.layers",{fault==2?3U:1U});
    }
    Buffer raw;
    integer(raw,0x46554747,4);integer(raw,3,4);integer(raw,1,8);integer(raw,count,8);
    raw.insert(raw.end(),fields.begin(),fields.end());
    text(raw,"token_embd.weight");integer(raw,2,4);integer(raw,2048,8);integer(raw,3,8);
    integer(raw,66,4);integer(raw,0,8);
    raw.resize((raw.size()+31)&~std::size_t(31));
    raw.resize(raw.size()+3*16*80);
    return raw;
}

void test(bool mtp_only,bool bad,bool signed_arrays=false,bool negative=false,unsigned fault=0) {
    auto raw=fixture(mtp_only,bad,signed_arrays,negative,fault);
    auto path=(std::filesystem::temp_directory_path()/"bytespec-config-XXXXXX").string();
    int fd=::mkstemp(path.data());
    if(fd<0) throw std::runtime_error("mkstemp failed");
    ::close(fd);
    struct Cleanup {std::string path;~Cleanup(){std::error_code ec;std::filesystem::remove(path,ec);}} cleanup{path};
    {
        std::ofstream f(path,std::ios::binary|std::ios::trunc);
        f.write(reinterpret_cast<const char*>(raw.data()),static_cast<std::streamsize>(raw.size()));
        require(bool(f),"fixture write");
    }
    bytespec::ModelFile model(path);
    auto metadata=model.metadata_value("qwen4exp.block_count");
    require(metadata.size()==4 && std::to_integer<unsigned>(metadata[0])==41,"raw metadata span");
    if(bad || negative || fault) {
        try {(void)bytespec::Qwen4Config::read(model);}
        catch(const std::exception&){return;}
        throw std::runtime_error("Expected invalid expert count rejection");
    }
    const auto c=bytespec::Qwen4Config::read(model);
    require(c.layers==41 && c.nextn_layers==1 && c.hc==4 && c.hc_rank==256,
            "Qwen4 HC geometry");
    require(c.embedding==2048 && c.vocab==3 && c.experts==256 && c.active_experts==8,
            "Qwen4 vocabulary and MoE");
    require(c.recurrent.size()==41 && c.recurrent.front() && !c.recurrent.back() &&
            c.compress_ratios.back()==4,"Qwen4 state layout");
    require(c.ssm_inner==4096 && c.rope_sections[2]==10,"Qwen4 rotary/recurrent geometry");
    require(mtp_only ? c.ple_layers.empty() && !c.ple_embedding
                     : c.ple_layers==std::vector<std::uint32_t>{1} && c.ple_embedding==128,
            "Qwen4 PLE conditional metadata");
}
}

int main() {
    try {test(false,false);test(true,false,true);test(false,true);test(false,false,true,true);for(unsigned fault=1;fault<=4;++fault) test(false,false,true,false,fault);}
    catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
