// The fetch tape: every core knows which weights and stored words it reads next, across blocks, layers and barriers. One cursor runs along
// that list ahead of the work and asks for the lines. It also moves while the core only computes or waits, when the memory would stand still.
#pragma once
#include <cstddef>
#include <cstdint>
#include <immintrin.h>

inline int TAPE = 1, TAPE_MOST = 256, TAPE_NEAR = 2048, TAPE_IDLE = 2048;   // on; most lines ahead of the work in memory-bound and in computing stretches; bytes of the near fetch
struct Tape {
    struct Run { const char * a, * b; uint64_t at; }; static constexpr int ROOM = 1024; Run run[ROOM];
    uint32_t head = 0, tail = 0; const char * p = nullptr, * e = nullptr; uint64_t issued = 0, used = 0, end = 0; bool off = true;   // counted in lines since the start of the tape
    uint32_t push(const void * from, size_t bytes) { const uint32_t id = tail++; Run & r = run[id % ROOM]; r.a = (const char *) ((uintptr_t) from & ~(uintptr_t) 63); r.b = (const char *) from + bytes; r.at = end; end += (r.b - r.a + 63) / 64; return id; }
    void clear() { head = tail; p = e = nullptr; issued = used = end; off = !TAPE; }
    // the work now starts run `id`
    void here(uint32_t id) { if (off) return; const Run & r = run[id % ROOM]; used = r.at; if (issued < used) { issued = used; head = id; p = e = nullptr; } }
    inline __attribute__((always_inline)) void go(int n) {
        while (n > 0) { if (p >= e) { if (head == tail) return; const Run & r = run[head++ % ROOM]; p = r.a; e = r.b; continue; } _mm_prefetch(p, _MM_HINT_T1); p += 64; issued++; n--; }
    }
    inline __attribute__((always_inline)) void tick(int lines) { if (off) return; used += lines; const int64_t lead = (int64_t) (issued - used); if (lead < TAPE_MOST) go(lead < 128 ? 2 * lines + 2 : lines + 1); }
    inline void idle(int lines) { if (off) return; if ((int64_t) (issued - used) < TAPE_IDLE) go(lines); }
};
inline thread_local Tape tape;
