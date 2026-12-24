#pragma once
#include <immintrin.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <numeric>
#include <sched.h>
#include <sys/mman.h>
#include <thread>
#include <unistd.h>
#include <vector>
using std::gcd;
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static void pin(int t) { cpu_set_t s; CPU_ZERO(&s); CPU_SET(t, &s); sched_setaffinity(0, sizeof s, &s); }
static char * buf; static size_t SIZE; static std::atomic<uint64_t> sink{0};
static void par(int T, std::function<void(int)> f) { std::vector<std::thread> th; for (int t = 0; t < T; t++) th.emplace_back([=] { pin(t); f(t); }); for (auto & x : th) x.join(); }
static void init(size_t n) { SIZE = n; buf = (char *) mmap(nullptr, n + (2 << 20), 3, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0); buf = (char *) (((uintptr_t) buf + (2 << 20) - 1) & ~(uintptr_t) ((2 << 20) - 1)); madvise(buf, n, MADV_HUGEPAGE); par(4, [=](int t) { for (size_t i = n / 4 * t; i < n / 4 * (t + 1); i += 64) *(uint64_t *) (buf + i) = i; }); }
static inline uint64_t read_all(const char * p, size_t n, int ahead = 3072) { __m512i s = _mm512_setzero_si512(); for (size_t i = 0; i < n; i += 256) { for (int k = 0; k < 256; k += 64) _mm_prefetch(p + i + k + ahead, _MM_HINT_T1); s = _mm512_xor_si512(s, _mm512_ternarylogic_epi64(_mm512_load_si512(p + i), _mm512_load_si512(p + i + 64), _mm512_load_si512(p + i + 128), 0x96)); s = _mm512_xor_si512(s, _mm512_load_si512(p + i + 192)); } return _mm512_reduce_add_epi64(s); }
