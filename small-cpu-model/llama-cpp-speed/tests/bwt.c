// GB/s for 1 to 4 threads, 8 streams each, and which pairs of cores disturb each other. Also latency.
#define _GNU_SOURCE
#include <immintrin.h>
#include <omp.h>
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
static char * P; static size_t N = 2UL << 30;
static double run(int mask, int S, double secs) {
    double tot = 0, t0 = omp_get_wtime(), t1 = 0;
    #pragma omp parallel num_threads(4) reduction(+:tot) reduction(max:t1)
    { int id = omp_get_thread_num(); cpu_set_t c; CPU_ZERO(&c); CPU_SET(id, &c); sched_setaffinity(0, sizeof c, &c);
      if (mask >> id & 1) { unsigned long r = id * 977 + (unsigned long) (t0 * 1e6); __m512i a = _mm512_setzero_si512(); const size_t piece = 512 << 10, per = piece / S;
        while (omp_get_wtime() - t0 < secs) { r = r * 6364136223846793005ul + 1442695040888963407ul; char * p = P + (r >> 33) % (N / piece) * piece;
          for (size_t o = 0; o < per; o += 64) for (int s = 0; s < S; s++) a = _mm512_add_epi64(a, _mm512_loadu_si512(p + s * per + o));
          tot += piece; } __asm__ volatile("" :: "v"(a)); t1 = omp_get_wtime(); } }
    return tot / (t1 - t0) / 1e9; }
int main() { P = mmap(0, N + (2 << 20), 3, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0); P = (char *) (((size_t) P + (2 << 20) - 1) & ~((size_t) (2 << 20) - 1)); madvise(P, N, MADV_HUGEPAGE);
    #pragma omp parallel for
    for (size_t i = 0; i < N; i += 2 << 20) memset(P + i, i, 2 << 20);
    { size_t n = (256 << 20) / 64, * next = (size_t *) P; size_t * perm = malloc(n * 8); for (size_t i = 0; i < n; i++) perm[i] = i; unsigned long r = 1; for (size_t i = n - 1; i; i--) { r = r * 6364136223846793005ul + 1; size_t j = (r >> 33) % (i + 1), t = perm[i]; perm[i] = perm[j]; perm[j] = t; }
      for (size_t i = 0; i < n; i++) next[perm[i] * 8] = perm[(i + 1) % n] * 8; size_t x = 0; double t = omp_get_wtime(); for (int i = 0; i < 3000000; i++) x = next[x]; printf("latency %.0f ns (%zu)\n", (omp_get_wtime() - t) / 3e6 * 1e9, x & 1); }
    for (int k = 0; k < 4; k++) { int m[] = {1, 2, 4, 8, 3, 5, 9, 6, 7, 15}; for (int i = 0; i < 10; i++) printf("%s%d%d%d%d: %.1f ", i ? "| " : "", m[i] & 1, m[i] >> 1 & 1, m[i] >> 2 & 1, m[i] >> 3 & 1, run(m[i], 8, .15)); printf("\n"); fflush(stdout); } }
