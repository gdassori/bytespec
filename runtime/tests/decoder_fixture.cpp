// Exercise the same stream parser and model code with a tiny text checkpoint.
#include "bytespec/decoder.hpp"
#include "bytespec/quant.hpp"
#include <iostream>
#include <string_view>

int main(int argc,char** argv) {
    if(argc!=4) return 2;
    if(!bytespec::ternary_avx2_available()) return 77;
    try {
        bytespec::decode_stream(argv[1],argv[2],std::cin,std::cout,
                                std::string_view(argv[3])=="pair",{3,128,2,8,64});
    } catch(const std::exception& e) {
        std::cerr<<e.what()<<'\n';
        return 1;
    }
}
