// Packed weight format shared by the quantizer and the engine.
//
// 16 output rows are stored together. Each group of G = 32 input columns has one 8-bit scale per row, then its
// codes: 8 vectors of 16 rows x 4 columns, b bits per code.
//   weight = base * scale(s) * level[window]
// Up to 4 bits, the window is 6 bits wide: the weight's own b bits, then the bits of the next columns in the same row
// (zeros after the last column of the group). So every weight can take 64 values, and the quantizer picks the path
// through the columns that fits best (trellis-coded quantization). With 5 and 6 bits the window is the code itself.
#pragma once
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <immintrin.h>
#include <string>
#include <vector>

constexpr int G = 32, R16 = 16;

// 3 exponent bits, 5 mantissa bits: 0.0078 to 1.97, steps of 1.6 to 3.1%
inline float scale_value(uint8_t s) { uint32_t u = ((uint32_t) s << 18) + (120u << 23); float f; memcpy(&f, &u, 4); return f; }
inline __m512 scale_values(__m128i s) { return _mm512_castsi512_ps(_mm512_add_epi32(_mm512_slli_epi32(_mm512_cvtepu8_epi32(s), 18), _mm512_set1_epi32(120 << 23))); }
inline __m512i scale_codes(__m512 r) {
    __m512i u = _mm512_sub_epi32(_mm512_castps_si512(r), _mm512_set1_epi32((120 << 23) - (1 << 17)));
    u = _mm512_srai_epi32(u, 18);
    return _mm512_min_epi32(_mm512_max_epi32(u, _mm512_setzero_si512()), _mm512_set1_epi32(255));
}

struct Levels { int bits = 4; int8_t c[64] = {}; float spread = 0; };   // c[window] in -127..127; spread: usual scale of a group whose weights have size 1

enum Order { BY_ROWS = 0, BY_COLS = 1 };   // BY_ROWS: strip after strip. BY_COLS: column group after column group.

struct QMat {
    int32_t rows = 0, cols = 0, order = BY_ROWS; float base = 1;
    std::vector<uint8_t> bits;      // per column group
    Levels levels[7];               // by number of bits, 2 to 6 used
    std::vector<uint8_t> data;
    int groups() const { return cols / G; }
    int strips() const { return rows / R16; }
    // Bytes of one strip (BY_ROWS) or one column group (BY_COLS), rounded up to whole cache lines
    size_t scale_bytes() const { return (((order == BY_ROWS ? groups() : strips()) * 16) + 63) / 64 * 64; }
    size_t block_bytes(int i) const {
        size_t n = scale_bytes();
        if (order == BY_ROWS) for (auto b : bits) n += 64 * b; else n += (size_t) strips() * 64 * bits[i];
        return n;
    }
    size_t block_offset(int i) const { if (order == BY_ROWS) return block_bytes(0) * i; size_t n = 0; for (int k = 0; k < i; k++) n += block_bytes(k); return n; }
    int blocks() const { return order == BY_ROWS ? strips() : groups(); }
    void write(FILE * f, const std::string & name) const {
        char nm[64] = {}; snprintf(nm, 64, "%s", name.c_str()); fwrite(nm, 1, 64, f);
        fwrite(&rows, 4, 1, f); fwrite(&cols, 4, 1, f); fwrite(&order, 4, 1, f); fwrite(&base, 4, 1, f);
        fwrite(bits.data(), 1, bits.size(), f); fwrite(levels, sizeof(Levels), 7, f);
        uint64_t n = data.size(); fwrite(&n, 8, 1, f); fwrite(data.data(), 1, n, f);
    }
    uint64_t pending = 0;   // data bytes that follow the header just read
    bool read_header(FILE * f, std::string & name) {
        char nm[64]; if (fread(nm, 1, 64, f) != 64) return false; name = nm;
        auto rd = [&](void * p, size_t n) { if (fread(p, 1, n, f) != n) { fprintf(stderr, "short read in %s\n", nm); exit(1); } };
        rd(&rows, 4); rd(&cols, 4); rd(&order, 4); rd(&base, 4); bits.resize(cols / G); rd(bits.data(), bits.size()); rd(levels, sizeof(levels));
        rd(&pending, 8); return true;
    }
    bool read_data(FILE * f) { data.resize(pending); return fread(data.data(), 1, pending, f) == pending; }
    void skip_data(FILE * f) { fseeko(f, pending, SEEK_CUR); }
};

// Codes of one strip and group, one byte each: code[32 columns][16 rows] <-> 64 * b bytes.
// Up to 4 bits: the bits of a row's 32 columns follow each other without gaps, and byte i of all 16 rows is stored together.
// 5 and 6 bits: a vector holds bytes [row][column % 4], every 8 codes (8 bytes in the vector) become b bytes.
inline void pack_group(const uint8_t code[G][R16], int b, uint8_t * out) {
    if (b <= 4) { memset(out, 0, 64 * b); for (int r = 0; r < 16; r++) for (int c = 0, at = 0; c < G; c++, at += b) { const unsigned u = (code[c][r] & ((1 << b) - 1)) << (at % 8); out[at / 8 * 16 + r] |= u; if (u > 255) out[(at / 8 + 1) * 16 + r] |= u >> 8; } return; }
    for (int k = 0; k < 8; k++) for (int q = 0; q < 8; q++) {
        uint64_t u = 0; for (int i = 0; i < 8; i++) u |= (uint64_t) code[4 * k + i % 4][2 * q + i / 4] << (b * i);
        memcpy(out + (8 * k + q) * b, &u, b);
    }
}
// Gives the window of every weight, which is the index into the levels
inline void unpack_group(const uint8_t * in, int b, uint8_t window[G][R16]) {
    if (b <= 4) { for (int r = 0; r < 16; r++) for (int c = 0; c < G; c++) { const int at = b * c; unsigned u = in[at / 8 * 16 + r]; if (at / 8 + 1 < 4 * b) u |= in[(at / 8 + 1) * 16 + r] << 8; window[c][r] = (u >> (at % 8)) & 63; } return; }
    for (int k = 0; k < 8; k++) for (int q = 0; q < 8; q++) {
        uint64_t u = 0; memcpy(&u, in + (8 * k + q) * b, b);
        for (int i = 0; i < 8; i++) window[4 * k + i % 4][2 * q + i / 4] = (u >> (b * i)) & ((1 << b) - 1);
    }
}
