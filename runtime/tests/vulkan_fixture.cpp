#include "bytespec/vulkan.hpp"
#include <iostream>
#include <string_view>

int main(int argc,char** argv) {
    if (argc!=4 || std::string_view(argv[3])!="pair") return 2;
    try {
        bytespec::vk::verify(argv[1],argv[2],std::cin,std::cout,{3,128,2,8,64},true);
    } catch (const std::exception& error) {
        std::cerr<<error.what()<<'\n';
        return 1;
    }
}
