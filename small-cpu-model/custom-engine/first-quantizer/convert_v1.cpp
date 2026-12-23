// Turns the first packed format (independent levels) into the new one without quantizing again: the window's low bits are the code itself.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <immintrin.h>
#include <string>
#include <vector>
namespace v1 {
#include "qformat.h"
}
#include "../src/qformat.h"
int main(int c, char ** v) {
    FILE * f = fopen(v[1], "rb"), * o = fopen(v[2], "wb"); v1::QMat q; std::string name; const std::string want = c > 3 ? v[3] : "@4"; long n = 0;
    while (q.read_header(f, name)) {
        if (name.size() < 2 || name.substr(name.size() - 2) != want) { q.skip_data(f); continue; }
        if (!q.read_data(f)) return 1;
        QMat r; r.rows = q.rows; r.cols = q.cols; r.order = q.order; r.base = q.base; r.bits = q.bits; const int b = q.bits[0]; r.levels[b].bits = b; for (int i = 0; i < 64; i++) r.levels[b].c[i] = q.levels[b].c[i & ((1 << b) - 1)];
        r.data = q.data; const size_t blk = r.block_bytes(0), sb = r.scale_bytes(); const int per = r.order == BY_ROWS ? r.groups() : r.strips();
        #pragma omp parallel for
        for (int i = 0; i < r.blocks(); i++) for (int k = 0; k < per; k++) { uint8_t code[G][R16]; const size_t at = blk * i + sb + (size_t) k * 64 * b; v1::unpack_group(q.data.data() + at, b, code); pack_group(code, b, r.data.data() + at); }
        r.write(o, name); n++;
    }
    fclose(o); printf("%ld matrices\n", n);
}
