#include "bytespec/gguf.hpp"

#include <exception>
#include <iostream>

int main(int argc, char** argv) {
    if (argc != 2) {
        std::cerr << "Usage: bytespec-inspect MODEL.gguf\n";
        return 2;
    }
    try {
        bytespec::ModelFile model(argv[1]);
        const auto& directory = model.directory();
        std::cout << directory.architecture << '\n';
        for (const auto& tensor : directory.tensors) {
            std::cout << tensor.name << '\t' << tensor.layout.name << '\t'
                      << tensor.bytes << '\t' << tensor.offset << '\n';
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return 0;
}
