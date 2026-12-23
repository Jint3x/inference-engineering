// products per tick with 256 and 512 bit wide registers, on 4 threads at once, data from the first cache
#include <immintrin.h>
#include <omp.h>
#include <stdio.h>
#include <x86intrin.h>
#define N 20000000L
int main() {
    double r[2][4];
    for (int round = 0; round < 3; round++) {
        #pragma omp parallel num_threads(4)
        {
            int me = omp_get_thread_num(); 
            #pragma omp barrier
            unsigned long t = __rdtsc();
            __asm__ volatile("mov %0, %%rcx\n1:\n"
              "vpdpbusd %%zmm30,%%zmm31,%%zmm0\nvpdpbusd %%zmm30,%%zmm31,%%zmm1\nvpdpbusd %%zmm30,%%zmm31,%%zmm2\nvpdpbusd %%zmm30,%%zmm31,%%zmm3\nvpdpbusd %%zmm30,%%zmm31,%%zmm4\nvpdpbusd %%zmm30,%%zmm31,%%zmm5\nvpdpbusd %%zmm30,%%zmm31,%%zmm6\nvpdpbusd %%zmm30,%%zmm31,%%zmm7\nvpdpbusd %%zmm30,%%zmm31,%%zmm8\nvpdpbusd %%zmm30,%%zmm31,%%zmm9\n"
              "dec %%rcx\njnz 1b\n" :: "r"(N/10) : "rcx","zmm0","zmm1","zmm2","zmm3","zmm4","zmm5","zmm6","zmm7","zmm8","zmm9");
            r[0][me] = (double) N / (__rdtsc() - t);
            #pragma omp barrier
            _mm256_zeroupper();
            t = __rdtsc();
            __asm__ volatile("mov %0, %%rcx\n1:\n"
              "vpdpbusd %%ymm30,%%ymm31,%%ymm0\nvpdpbusd %%ymm30,%%ymm31,%%ymm1\nvpdpbusd %%ymm30,%%ymm31,%%ymm2\nvpdpbusd %%ymm30,%%ymm31,%%ymm3\nvpdpbusd %%ymm30,%%ymm31,%%ymm4\nvpdpbusd %%ymm30,%%ymm31,%%ymm5\nvpdpbusd %%ymm30,%%ymm31,%%ymm6\nvpdpbusd %%ymm30,%%ymm31,%%ymm7\nvpdpbusd %%ymm30,%%ymm31,%%ymm8\nvpdpbusd %%ymm30,%%ymm31,%%ymm9\n"
              "dec %%rcx\njnz 1b\n" :: "r"(N/10) : "rcx","xmm0","xmm1","xmm2","xmm3","xmm4","xmm5","xmm6","xmm7","xmm8","xmm9");
            r[1][me] = (double) N / (__rdtsc() - t);
        }
        printf("512: %.2f %.2f %.2f %.2f   256: %.2f %.2f %.2f %.2f per tick\n", r[0][0], r[0][1], r[0][2], r[0][3], r[1][0], r[1][1], r[1][2], r[1][3]);
    }
}
