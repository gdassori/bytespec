#include "bytespec/vocab_binding.hpp"
#include <exception>
#include <iostream>
#include <utility>

template<class T>
concept CanBind = requires(T&& model) {
    bytespec::bind_split_vocabulary(std::forward<T>(model), 128, 3);
};
static_assert(CanBind<const bytespec::ModelFile&>);
static_assert(!CanBind<bytespec::ModelFile>);
static_assert(!CanBind<const bytespec::ModelFile>);

int main(int argc, char** argv) {
    if (argc != 2) return 2;
    try {
        const bytespec::ModelFile model(argv[1]);
        const auto bound = bytespec::bind_split_vocabulary(model, 128, 3);
        if (bound.width != 128 || bound.hi_rows != 1 || bound.lo_rows != 2 ||
            bound.hi.size() != 108 || bound.lo.size() != 160 || bound.permutation.size() != 12 ||
            bound.hi.data() != model.tensor("output_hi.weight").data() ||
            bound.lo.data() != model.tensor("output_lo.weight").data() ||
            bound.permutation.data() != model.tensor("output_inv_perm").data() ||
            bound.hi.front() != std::byte{11} || bound.lo.front() != std::byte{22} ||
            bound.permutation.front() != std::byte{2}) return 3;
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
