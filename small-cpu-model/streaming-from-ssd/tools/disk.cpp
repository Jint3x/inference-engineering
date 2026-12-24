// disk FILE SECONDS CELL...: reading speed of a file. A cell is direct|cache:seq|rand:BYTES:THREADS:DEPTH (requests on the way per thread, io_uring; depth 0 = plain pread)
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <string>
#include <thread>
#include <vector>
#include <fcntl.h>
#include <linux/io_uring.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/uio.h>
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
int main(int c, char ** v) {
    const double secs = atof(v[2]);
    for (int k = 3; k < c; k++) {
        char how[16], ord[16]; long B; int T, Q; if (sscanf(v[k], "%15[^:]:%15[^:]:%ld:%d:%d", how, ord, &B, &T, &Q) != 5) return 1;
        const bool direct = !strcmp(how, "direct"), rnd = !strcmp(ord, "rand"); const int f = open(v[1], O_RDONLY | (direct ? O_DIRECT : 0)); struct stat s; fstat(f, &s); const uint64_t N = s.st_size / B;
        std::atomic<uint64_t> next{(uint64_t) (now() * 1e3) * 7919 % N}, bytes{0}; std::vector<double> lat; std::vector<std::vector<double>> ls(T); std::vector<std::thread> th; const double a = now(), end = a + secs;
        for (int t = 0; t < T; t++) th.emplace_back([&, t] {
            const int q = std::max(Q, 1); auto * buf = (char *) mmap(nullptr, B * q + (2 << 20), 3, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0); madvise(buf, B * q, MADV_HUGEPAGE); memset(buf, 1, B * q); uint64_t r = 88172645463325252ull * (t + 1) + (uint64_t) (a * 1e6);
            auto at = [&] { if (!rnd) return next.fetch_add(1) % N * B; r ^= r << 13; r ^= r >> 7; r ^= r << 17; return r % N * B; }; uint64_t got = 0;
            if (!Q) { while (now() < end) { const double x = now(); const long n = pread(f, buf, B, at()); if (n != B) { perror("pread"); exit(1); } got += n; ls[t].push_back(now() - x); } }
            else { Ring g(q); std::vector<double> t0(q); for (int i = 0; i < q; i++) { t0[i] = now(); g.add(f, buf + i * B, B, at(), i); } g.go(q, 0); int out = q;
                while (out) { g.go(0, 1); unsigned h = *g.ch, e = __atomic_load_n(g.ct, __ATOMIC_ACQUIRE), sub = 0; for (; h != e; h++) { auto & x = g.cq[h & *g.cm]; if (x.res != B) { fprintf(stderr, "read %d\n", x.res); exit(1); } const int i = x.user_data; const double y = now(); ls[t].push_back(y - t0[i]); got += B; if (y < end) { t0[i] = y; g.add(f, buf + i * B, B, at(), i); sub++; } else out--; } __atomic_store_n(g.ch, h, __ATOMIC_RELEASE); if (sub) g.go(sub, 0); } }
            bytes += got; munmap(buf, B * q + (2 << 20)); });
        for (auto & x : th) x.join(); const double d = now() - a; for (auto & x : ls) lat.insert(lat.end(), x.begin(), x.end()); std::sort(lat.begin(), lat.end());
        printf("%-34s %8.0f MB/s  %7.0f reads/s  wait ms: half %.2f  99%% %.2f\n", v[k], bytes / d / 1e6, bytes / B / d, lat[lat.size() / 2] * 1e3, lat[lat.size() * 99 / 100] * 1e3); fflush(stdout); close(f);
    }
}
