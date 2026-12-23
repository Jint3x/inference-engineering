#define _GNU_SOURCE
#include <immintrin.h>
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
// Read speed like the kernels do: 144-byte blocks, sequential inside 590 KB matrices, jumping between matrices.
int main(int c,char**v){ size_t sz=4ull<<30; int huge=atoi(v[1]), pf=atoi(v[2]), jump=atoi(v[3]), work=atoi(v[4]);
 char*p; posix_memalign((void**)&p,2<<20,sz); madvise(p,sz,huge?MADV_HUGEPAGE:MADV_NOHUGEPAGE);
 #pragma omp parallel for
 for(size_t i=0;i<sz;i+=4096) memset(p+i,1,4096);
 for(int r=0;r<3;r++){ double t=omp_get_wtime(); size_t M=589824, n=sz/M; int S=0;
 #pragma omp parallel reduction(+:S)
 { int id=omp_get_thread_num(),nt=omp_get_num_threads(); __m512i a=_mm512_setzero_si512();
  for(size_t m=0;m<n;m++){ size_t mm=jump?(m*7919)%n:m; char*q=p+mm*M+id*(M/nt); size_t len=M/nt;
   for(size_t i=0;i+64<=len;i+=64){ if(pf)_mm_prefetch(q+i+pf,_MM_HINT_T0); __m512i x=_mm512_loadu_si512(q+i); a=_mm512_add_epi32(a,x); for(int w=0;w<work;w++) a=_mm512_dpbusd_epi32(a,x,a);} }
  S+=_mm512_reduce_add_epi32(a);} t=omp_get_wtime()-t; if(r) printf("huge %d pf %d jump %d work %d: %.1f GB/s %d\n",huge,pf,jump,work,n*M/t/1e9,S&1);} }
