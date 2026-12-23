// Original weights (safetensors, memory-mapped) and the model's sizes.
#pragma once
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

constexpr int D = 2048, HEADS = 32, KVH = 2, HD = 128, QD = HEADS * HD, KD = KVH * HD;
constexpr int LAYERS = 28, EXPERTS = 160, TOPK = 16, EH = 512, DENSE_H = 8192, VOCAB = 130560;
constexpr float ROUTE_SCALE = 3.66f, EPS = 1e-6f;
constexpr double ROPE_THETA = 5e6;

struct Tensor { const uint8_t * data = nullptr; std::string dtype; std::vector<int64_t> shape; size_t bytes = 0; };

struct Weights {
    std::unordered_map<std::string, Tensor> t;
    Weights() {}
    explicit Weights(const std::string & dir) {
        for (int f = 0; f < 6; f++) {
            std::string path = dir + "/model-0000" + std::to_string(f) + "-of-00006.safetensors";
            int fd = open(path.c_str(), O_RDONLY);
            if (fd < 0) { if (f) continue; perror(path.c_str()); exit(1); }   // small_weights.py makes one file with what the engine needs
            struct stat st; fstat(fd, &st);
            auto * p = (const uint8_t *) mmap(nullptr, st.st_size, PROT_READ, MAP_SHARED, fd, 0);
            close(fd);
            uint64_t n; memcpy(&n, p, 8);
            parse(std::string((const char *) p + 8, n), p + 8 + n);
        }
    }
    // The header is flat JSON: "name":{"dtype":"BF16","shape":[a,b],"data_offsets":[x,y]}
    void parse(const std::string & h, const uint8_t * base) {
        size_t i = 1;
        while (true) {
            size_t a = h.find('"', i); if (a == std::string::npos) break;
            size_t b = h.find('"', a + 1);
            std::string name = h.substr(a + 1, b - a - 1);
            size_t open_ = h.find('{', b), close_ = h.find('}', open_);
            std::string body = h.substr(open_, close_ - open_);
            i = close_ + 1;
            if (name == "__metadata__") continue;
            Tensor x;
            size_t d = body.find("\"dtype\""); d = body.find('"', body.find(':', d)); x.dtype = body.substr(d + 1, body.find('"', d + 1) - d - 1);
            const char * s = body.c_str() + body.find('[', body.find("\"shape\"")) + 1;
            while (*s != ']') { char * e; x.shape.push_back(strtoll(s, &e, 10)); s = *e == ',' ? e + 1 : e; }
            const char * o = body.c_str() + body.find('[', body.find("\"data_offsets\"")) + 1;
            char * e; size_t from = strtoull(o, &e, 10), to = strtoull(e + 1, nullptr, 10);
            x.data = base + from; x.bytes = to - from;
            t[name] = x;
        }
    }
    const Tensor & get(const std::string & n) const { auto it = t.find(n); if (it == t.end()) { fprintf(stderr, "missing %s\n", n.c_str()); exit(1); } return it->second; }
    const uint16_t * bf16(const std::string & n) const { const auto & x = get(n); if (x.dtype != "BF16") { fprintf(stderr, "%s is %s\n", n.c_str(), x.dtype.c_str()); exit(1); } return (const uint16_t *) x.data; }
    static std::string layer(int l, const std::string & rest) { return "model.layers." + std::to_string(l) + "." + rest; }
    static std::string expert(int l, int e, const char * proj) { return layer(l, "mlp.experts." + std::to_string(e) + "." + proj + ".weight"); }
};

inline float bf16_to_float(uint16_t v) { uint32_t u = (uint32_t) v << 16; float f; memcpy(&f, &u, 4); return f; }

inline std::vector<int32_t> read_tokens(const char * path) {
    FILE * f = fopen(path, "rb"); if (!f) { perror(path); exit(1); }
    fseek(f, 0, SEEK_END); size_t n = ftell(f) / 4; rewind(f);
    std::vector<int32_t> t(n); if (fread(t.data(), 4, n, f) != n) exit(1); fclose(f); return t;
}
