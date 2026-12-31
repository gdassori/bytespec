#include "bytespec/kv_state.hpp"

#include <array>
#include <cassert>
#include <limits>
#include <stdexcept>
#include <vector>

using bytespec::DenseKvState;

template<class Exception, class F>
void rejects(F f) {
    bool rejected = false;
    try { f(); } catch (const Exception&) { rejected = true; }
    assert(rejected);
}

int main() {
    // Unequal K and V widths catch stride and head-index mistakes.
    DenseKvState cache(2, 2, 3, 3);
    const std::array<float, 8> k{1,2,3,4,5,6,7,8};
    const std::array<float, 12> v{11,12,13,14,15,16,17,18,19,20,21,22};
    cache.append(k,v);
    assert(cache.size() == 2);
    for (std::size_t t = 0; t < 2; ++t) {
        for (std::size_t h = 0; h < 2; ++h) {
            for (std::size_t i = 0; i < 2; ++i)
                assert(cache.key(t,h)[i] == k[t*4+h*2+i]);
            for (std::size_t i = 0; i < 3; ++i)
                assert(cache.value(t,h)[i] == v[t*6+h*3+i]);
        }
    }
    rejects<std::out_of_range>([&]{ (void)cache.key(2,0); });
    rejects<std::out_of_range>([&]{ (void)cache.value(0,2); });
    rejects<std::out_of_range>([&]{ cache.truncate(3); });
    rejects<std::length_error>([&]{ cache.append(k,v); });
    rejects<std::invalid_argument>([&]{ cache.append(std::span(k).first(3),v); });
    rejects<std::invalid_argument>([&]{ cache.append(std::span(k).first(4),v); });
    auto bad = v;
    bad.back() = std::numeric_limits<float>::quiet_NaN();
    cache.truncate(1);
    rejects<std::invalid_argument>([&]{ cache.append(k,bad); });
    assert(cache.size() == 1 && cache.value(0,1)[2] == 16);
    cache.append(std::span(k).last(4),std::span(v).last(6));
    cache.truncate(1);
    const std::array<float,4> correction{31,32,33,34};
    const std::array<float,6> corrected_values{41,42,43,44,45,46};
    cache.append(correction,corrected_values);
    assert(cache.key(0,1)[1] == 4 && cache.key(1,1)[1] == 34);
    assert(cache.value(1,1)[2] == 46);
    cache.truncate(0);
    cache.append({},{});
    assert(cache.size() == 0);
    rejects<std::out_of_range>([&]{ (void)cache.key(0,0); });

    DenseKvState alias(1,2,3,2);
    alias.append(std::span(k).first(2),std::span(v).first(3));
    alias.append(alias.key(0,0),alias.value(0,0));
    assert(alias.key(1,0)[1] == 2 && alias.value(1,0)[2] == 13);

    rejects<std::invalid_argument>([]{ DenseKvState x(0,2,3,2); });
    rejects<std::invalid_argument>([]{ DenseKvState x(1,0,3,2); });
    rejects<std::invalid_argument>([]{ DenseKvState x(1,2,0,2); });
    rejects<std::invalid_argument>([]{ DenseKvState x(1,2,3,0); });
    rejects<std::invalid_argument>([]{
        DenseKvState x(std::numeric_limits<std::size_t>::max(),2,3,2);
    });
    rejects<std::invalid_argument>([]{
        DenseKvState x(1,std::numeric_limits<std::size_t>::max(),1,1);
    });
    rejects<std::invalid_argument>([]{
        DenseKvState x(1,2,3,std::numeric_limits<std::size_t>::max());
    });

    // Every rejected prefix, including the empty and complete prefixes,
    // must equal a freshly rebuilt control after correction.
    constexpr std::size_t n = 6;
    std::vector<float> keys(n*4), values(n*6);
    for (std::size_t i=0; i<keys.size(); ++i) keys[i]=static_cast<float>(i);
    for (std::size_t i=0; i<values.size(); ++i) values[i]=-static_cast<float>(i);
    for (std::size_t retained=0; retained<=n; ++retained) {
        DenseKvState actual(2,2,3,n+1), fresh(2,2,3,n+1);
        actual.append(keys,values);
        actual.truncate(retained);
        fresh.append(std::span(keys).first(retained*4),
                     std::span(values).first(retained*6));
        actual.append(correction,corrected_values);
        fresh.append(correction,corrected_values);
        assert(actual.size() == fresh.size());
        for (std::size_t t=0; t<actual.size(); ++t) {
            for (std::size_t h=0; h<2; ++h) {
                for (std::size_t i=0; i<2; ++i)
                    assert(actual.key(t,h)[i] == fresh.key(t,h)[i]);
                for (std::size_t i=0; i<3; ++i)
                    assert(actual.value(t,h)[i] == fresh.value(t,h)[i]);
            }
        }
    }
}
