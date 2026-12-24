// replay TRACE IMAGE SHARE% MODE READS WORDS_PER_PASS: plays recorded expert choices against the disk with a cache of SHARE% of the experts (often+recent rule). Milliseconds per word spent waiting for the disk.
// MODE: map (page faults through the file cache, one after another), one (direct, one expert after another), all (all missing experts of a layer at once), split (the same, every expert in pieces of 420 KB)
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <fcntl.h>
#include <linux/io_uring.h>
#include <sys/syscall.h>
#include <sys/mman.h>
#include <unistd.h>
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
struct Ring {   // the smallest io_uring that works, without a library
    int fd; unsigned *sh, *st, *sm, *sa, *ch, *ct, *cm; io_uring_sqe * sq; io_uring_cqe * cq;
    explicit Ring(unsigned n) {
        io_uring_params p{}; fd = syscall(__NR_io_uring_setup, n, &p); if (fd < 0) { perror("io_uring_setup"); exit(1); }
        auto * a = (char *) mmap(nullptr, p.sq_off.array + p.sq_entries * 4, 3, MAP_SHARED | MAP_POPULATE, fd, IORING_OFF_SQ_RING);
        auto * b = (char *) mmap(nullptr, p.cq_off.cqes + p.cq_entries * sizeof(io_uring_cqe), 3, MAP_SHARED | MAP_POPULATE, fd, IORING_OFF_CQ_RING);
        sq = (io_uring_sqe *) mmap(nullptr, p.sq_entries * sizeof(io_uring_sqe), 3, MAP_SHARED | MAP_POPULATE, fd, IORING_OFF_SQES);
        sh = (unsigned *) (a + p.sq_off.head); st = (unsigned *) (a + p.sq_off.tail); sm = (unsigned *) (a + p.sq_off.ring_mask); sa = (unsigned *) (a + p.sq_off.array);
        ch = (unsigned *) (b + p.cq_off.head); ct = (unsigned *) (b + p.cq_off.tail); cm = (unsigned *) (b + p.cq_off.ring_mask); cq = (io_uring_cqe *) (b + p.cq_off.cqes);
    }
    ~Ring() { close(fd); }
    void add(int f, void * to, unsigned n, uint64_t at, uint64_t id) { unsigned t = *st, i = t & *sm; io_uring_sqe & s = sq[i]; memset(&s, 0, sizeof s); s.opcode = IORING_OP_READ; s.fd = f; s.addr = (uint64_t) to; s.len = n; s.off = at; s.user_data = id; sa[i] = i; __atomic_store_n(st, t + 1, __ATOMIC_RELEASE); }
    void go(unsigned n, unsigned wait) { if (syscall(__NR_io_uring_enter, fd, n, wait, IORING_ENTER_GETEVENTS, nullptr, 0) < 0) { perror("enter"); exit(1); } }
};
int main(int, char ** v) {
    const size_t E = 1712128, FROM = 1ull << 30; const int N = 4320, C = N * atoi(v[3]) / 100, Q = atoi(v[5]), P = atoi(v[6]); const std::string mode = v[4];
    std::vector<uint8_t> t; { FILE * f = fopen(v[1], "rb"); uint8_t b[432]; while (fread(b, 432, 1, f)) t.insert(t.end(), b, b + 432); fclose(f); } const int W = t.size() / 432, S = W / 4, END = std::min(W, S + 400);
    const int f = open(v[2], O_RDONLY | (mode == "map" ? 0 : O_DIRECT)); if (f < 0) return 1; auto * m = (const char *) mmap(nullptr, FROM + N * E, PROT_READ, MAP_SHARED, f, 0); if (mode == "map") madvise((void *) m, FROM + N * E, MADV_NORMAL);
    auto * mem = (char *) aligned_alloc(2 << 20, (C * E + (2 << 20) - 1) >> 21 << 21); madvise(mem, C * E, MADV_HUGEPAGE); for (size_t i = 0; i < C * E; i += 4096) mem[i] = 1;
    struct Read { size_t from; char * to; size_t n; }; std::vector<Read> q;
    Ring ring(256);
    std::vector<int> slot(N, -1), own(C, -1); std::vector<double> freq(N, 0), seen(N, 0); int used = 0; double wait = 0; long miss = 0, uses = 0, layers = 0, clock = 0; std::vector<double> per;
    for (int w = 0; w + P <= END; w += P) { double here = 0; for (int l = 0; l < 27; l++) { int need[256], n = 0; for (int p = 0; p < P; p++) for (int i = 0; i < 16; i++) { const int e = l * 160 + t[((size_t) (w + p) * 27 + l) * 16 + i]; if (std::find(need, need + n, e) == need + n) need[n++] = e; }
            clock += 16; q.clear(); int lost = 0; for (int i = 0; i < n; i++) { const int e = need[i]; freq[e] = freq[e] * std::exp2((seen[e] - clock) / (432. * 128)) + 1; seen[e] = clock; if (w >= S) uses++; if (slot[e] >= 0) continue; lost++; int s;
                if (used < C) s = used++; else { double low = 1e300; s = 0; for (int k = 0; k < C; k++) { const int o = own[k]; if (seen[o] == clock && slot[o] == k) continue; const double x = std::log2(freq[o]) + seen[o] / (432. * 128); if (x < low) { low = x; s = k; } } slot[own[s]] = -1; }
                own[s] = e; slot[e] = s; const size_t piece = mode == "split" ? E / 4 / 4096 * 4096 + 4096 : E; for (size_t o = 0; o < E; o += piece) q.push_back({FROM + e * E + o, mem + s * E + o, std::min(piece, E - o)}); }
            if (w < S) continue;   // warming up: only the bookkeeping
            miss += lost; if (!lost) continue; layers++; const double a = now();
            if (mode == "map") for (auto & r : q) { volatile char s = 0; for (size_t o = 0; o < r.n; o += 4096) s += m[r.from + o]; }
            else if (mode == "one") for (auto & r : q) { if (pread(f, r.to, r.n, r.from) != (ssize_t) r.n) return 1; }
            else { int sent = 0, back = 0; const int all = q.size(); while (back < all) { int k = 0; for (; sent < all && sent - back < Q; sent++, k++) ring.add(f, q[sent].to, q[sent].n, q[sent].from, sent); ring.go(k, 1);
                unsigned h = *ring.ch, e = __atomic_load_n(ring.ct, __ATOMIC_ACQUIRE); for (; h != e; h++, back++) { auto & x = ring.cq[h & *ring.cm]; if (x.res != (int) q[x.user_data].n) { fprintf(stderr, "read %d\n", x.res); exit(1); } } __atomic_store_n(ring.ch, h, __ATOMIC_RELEASE); } }
            here += now() - a; if (mode == "map") for (auto & r : q) { madvise((void *) (m + r.from), r.n, MADV_DONTNEED); posix_fadvise(f, r.from, r.n, POSIX_FADV_DONTNEED); } }
        if (w >= S) { wait += here; per.push_back(here * 1e3); } }
    std::sort(per.begin(), per.end()); printf("%-10s cache %2d %%, %-5s %2d reads at once, %d words per pass: %5.1f experts missing per pass (%.1f %% found), %6.1f ms per pass waiting, half below %.1f, worst 1 %% above %.1f; %.2f GB/s\n", strrchr(v[1], '/') ? strrchr(v[1], '/') + 1 : v[1], atoi(v[3]), v[4], Q, P, (double) miss / per.size(), 100 - 100. * miss / uses, wait / per.size() * 1e3, per[per.size() / 2], per[per.size() * 99 / 100], miss * E / wait / 1e9); fflush(stdout);
}
