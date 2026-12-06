// Minimal GGUF reader: mmap the file, parse the header, expose KV pairs and tensor views.
// GGUF layout (v3):
//   magic "GGUF" | u32 version | u64 n_tensors | u64 n_kv
//   n_kv   x { string key | u32 type | value }
//   n_tens x { string name | u32 n_dims | u64 dims[n_dims] | u32 ggml_type | u64 offset }
//   padding to `general.alignment` (default 32), then the tensor data blob.
#pragma once
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

// Only the ggml type ids we may meet. Values are fixed by the GGUF spec.
enum GgmlType : uint32_t {
    T_F32 = 0, T_F16 = 1, T_Q4_0 = 2, T_Q4_1 = 3, T_Q5_0 = 6, T_Q5_1 = 7, T_Q8_0 = 8,
    T_Q2_K = 10, T_Q3_K = 11, T_Q4_K = 12, T_Q5_K = 13, T_Q6_K = 14, T_Q8_K = 15,
    T_IQ2_XXS = 16, T_IQ2_XS = 17, T_IQ3_XXS = 18, T_IQ1_S = 19, T_IQ4_NL = 20,
    T_IQ3_S = 21, T_IQ2_S = 22, T_IQ4_XS = 23, T_IQ1_M = 29, T_BF16 = 30,
};

struct TypeInfo { const char *name; int block; int bytes; };  // elements per block, bytes per block

inline TypeInfo type_info(uint32_t t) {
    switch (t) {
        case T_F32:     return {"F32", 1, 4};
        case T_F16:     return {"F16", 1, 2};
        case T_BF16:    return {"BF16", 1, 2};
        case T_Q4_0:    return {"Q4_0", 32, 18};
        case T_Q4_1:    return {"Q4_1", 32, 20};
        case T_Q5_0:    return {"Q5_0", 32, 22};
        case T_Q5_1:    return {"Q5_1", 32, 24};
        case T_Q8_0:    return {"Q8_0", 32, 34};
        case T_Q2_K:    return {"Q2_K", 256, 84};
        case T_Q3_K:    return {"Q3_K", 256, 110};
        case T_Q4_K:    return {"Q4_K", 256, 144};
        case T_Q5_K:    return {"Q5_K", 256, 176};
        case T_Q6_K:    return {"Q6_K", 256, 210};
        case T_IQ2_XXS: return {"IQ2_XXS", 256, 66};
        case T_IQ2_XS:  return {"IQ2_XS", 256, 74};
        case T_IQ2_S:   return {"IQ2_S", 256, 82};
        case T_IQ3_XXS: return {"IQ3_XXS", 256, 98};
        case T_IQ3_S:   return {"IQ3_S", 256, 110};
        case T_IQ1_S:   return {"IQ1_S", 256, 50};
        case T_IQ1_M:   return {"IQ1_M", 256, 56};
        case T_IQ4_NL:  return {"IQ4_NL", 32, 18};
        case T_IQ4_XS:  return {"IQ4_XS", 256, 136};
        default:        return {"?", 0, 0};
    }
}

struct GgufTensor {
    std::string name;
    uint32_t type;
    std::vector<uint64_t> dims;  // dims[0] is the contiguous (row) dimension
    const uint8_t *data;
    uint64_t nbytes;
    uint64_t ne() const { uint64_t n = 1; for (auto d : dims) n *= d; return n; }
    uint64_t row_bytes() const { auto ti = type_info(type); return dims[0] / ti.block * ti.bytes; }
};

struct GgufValue {
    uint32_t type = 0;            // gguf value type
    double num = 0;               // any scalar, widened
    std::string str;
    uint32_t arr_type = 0;
    uint64_t arr_n = 0;
    const uint8_t *arr_data = nullptr;  // raw pointer into the mapping (arrays)
};

class Gguf {
public:
    std::map<std::string, GgufValue> kv;
    std::map<std::string, GgufTensor> tensors;
    std::vector<std::string> tensor_order;

    std::string path;
    explicit Gguf(const char *path_) : path(path_) {
        const char *path = path_;
        fd_ = open(path, O_RDONLY);
        if (fd_ < 0) { perror(path); exit(1); }
        struct stat st; fstat(fd_, &st); size_ = st.st_size;
        base_ = (const uint8_t *)mmap(nullptr, size_, PROT_READ, MAP_SHARED, fd_, 0);
        if (base_ == MAP_FAILED) { perror("mmap"); exit(1); }
        p_ = base_;
        if (memcmp(p_, "GGUF", 4) != 0) { fprintf(stderr, "not a GGUF file\n"); exit(1); }
        p_ += 4;
        uint32_t version = rd<uint32_t>();
        if (version != 3) { fprintf(stderr, "unsupported GGUF version %u\n", version); exit(1); }
        uint64_t n_tensors = rd<uint64_t>(), n_kv = rd<uint64_t>();
        for (uint64_t i = 0; i < n_kv; i++) {
            std::string key = rd_str();
            kv[key] = rd_value(rd<uint32_t>());
        }
        std::vector<uint64_t> offsets;
        for (uint64_t i = 0; i < n_tensors; i++) {
            GgufTensor t;
            t.name = rd_str();
            uint32_t nd = rd<uint32_t>();
            for (uint32_t d = 0; d < nd; d++) t.dims.push_back(rd<uint64_t>());
            t.type = rd<uint32_t>();
            offsets.push_back(rd<uint64_t>());
            tensor_order.push_back(t.name);
            tensors[t.name] = t;
        }
        uint64_t align = kv.count("general.alignment") ? (uint64_t)kv["general.alignment"].num : 32;
        uint64_t data_start = ((p_ - base_) + align - 1) / align * align;
        for (size_t i = 0; i < tensor_order.size(); i++) {
            auto &t = tensors[tensor_order[i]];
            auto ti = type_info(t.type);
            if (!ti.block) { fprintf(stderr, "tensor %s: unknown type %u\n", t.name.c_str(), t.type); exit(1); }
            t.nbytes = t.ne() / ti.block * ti.bytes;
            t.data = base_ + data_start + offsets[i];
            if (data_start + offsets[i] + t.nbytes > size_) { fprintf(stderr, "tensor %s out of file bounds\n", t.name.c_str()); exit(1); }
        }
    }
    ~Gguf() { munmap((void *)base_, size_); close(fd_); }
    const uint8_t *map_base() const { return base_; }
    size_t map_size() const { return size_; }

    const GgufTensor *find(const std::string &name) const {
        auto it = tensors.find(name);
        return it == tensors.end() ? nullptr : &it->second;
    }
    const GgufTensor &get(const std::string &name) const {
        auto t = find(name);
        if (!t) { fprintf(stderr, "missing tensor %s\n", name.c_str()); exit(1); }
        return *t;
    }
    double num(const std::string &key) const {
        auto it = kv.find(key);
        if (it == kv.end()) { fprintf(stderr, "missing key %s\n", key.c_str()); exit(1); }
        return it->second.num;
    }
    // Integer array read at full 64-bit precision (num() goes through a double and would lose the low
    // bits of the PLE hash multipliers). Accepts u8..i64 element types.
    std::vector<uint64_t> u64_array(const std::string &key) const {
        const GgufValue &v = kv.at(key);
        static const int sz[] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
        if (v.type != 9 || v.arr_type >= 13 || v.arr_type == 6 || v.arr_type == 12 || !sz[v.arr_type]) {
            fprintf(stderr, "%s is not an integer array\n", key.c_str()); exit(1);
        }
        std::vector<uint64_t> out(v.arr_n);
        const int s = sz[v.arr_type];
        for (uint64_t i = 0; i < v.arr_n; i++) { uint64_t x = 0; memcpy(&x, v.arr_data + i * s, s); out[i] = x; }
        return out;
    }
    // String array element access (tokenizer vocab/merges). Walks the array once and caches offsets.
    std::vector<std::string> str_array(const std::string &key) const {
        const GgufValue &v = kv.at(key);
        std::vector<std::string> out; out.reserve(v.arr_n);
        const uint8_t *q = v.arr_data;
        for (uint64_t i = 0; i < v.arr_n; i++) {
            uint64_t n; memcpy(&n, q, 8); q += 8;
            out.emplace_back((const char *)q, n); q += n;
        }
        return out;
    }

private:
    int fd_; size_t size_; const uint8_t *base_, *p_;

    template <typename T> T rd() { T v; memcpy(&v, p_, sizeof(T)); p_ += sizeof(T); return v; }
    std::string rd_str() { uint64_t n = rd<uint64_t>(); std::string s((const char *)p_, n); p_ += n; return s; }

    static int scalar_size(uint32_t t) {
        // 0:u8 1:i8 2:u16 3:i16 4:u32 5:i32 6:f32 7:bool 10:u64 11:i64 12:f64
        static const int sz[] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
        return t < 13 ? sz[t] : 0;
    }
    double rd_scalar(uint32_t t) {
        switch (t) {
            case 0: return rd<uint8_t>();  case 1: return rd<int8_t>();
            case 2: return rd<uint16_t>(); case 3: return rd<int16_t>();
            case 4: return rd<uint32_t>(); case 5: return rd<int32_t>();
            case 6: return rd<float>();    case 7: return rd<uint8_t>();
            case 10: return (double)rd<uint64_t>(); case 11: return (double)rd<int64_t>();
            case 12: return rd<double>();
        }
        fprintf(stderr, "bad gguf scalar type %u\n", t); exit(1);
    }
    GgufValue rd_value(uint32_t t) {
        GgufValue v; v.type = t;
        if (t == 8) { v.str = rd_str(); return v; }
        if (t == 9) {
            v.arr_type = rd<uint32_t>(); v.arr_n = rd<uint64_t>(); v.arr_data = p_;
            if (v.arr_type == 8) for (uint64_t i = 0; i < v.arr_n; i++) rd_str();
            else p_ += v.arr_n * scalar_size(v.arr_type);
            return v;
        }
        v.num = rd_scalar(t);
        return v;
    }
};
