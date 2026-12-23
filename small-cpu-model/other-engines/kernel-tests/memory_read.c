// Read bandwidth and int8 dot throughput per thread count.
#include <immintrin.h>
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/mman.h>
static double rd(char*b,size_t n,int t,int reps){
  double t0=omp_get_wtime(); long long s=0;
  #pragma omp parallel num_threads(t) reduction(+:s)
  { int id=omp_get_thread_num(); size_t c=n/t/64*64; char*p=b+c*id; __m512i a=_mm512_setzero_si512(),a1=a,a2=a,a3=a;
    for(int r=0;r<reps;r++) for(size_t i=0;i+256<=c;i+=256){
      a=_mm512_xor_si512(a,_mm512_load_si512(p+i)); a1=_mm512_xor_si512(a1,_mm512_load_si512(p+i+64));
      a2=_mm512_xor_si512(a2,_mm512_load_si512(p+i+128)); a3=_mm512_xor_si512(a3,_mm512_load_si512(p+i+192)); }
    s+=_mm512_reduce_add_epi64(_mm512_xor_si512(_mm512_xor_si512(a,a1),_mm512_xor_si512(a2,a3))); }
  double d=omp_get_wtime()-t0; volatile long long k=s; (void)k; return (double)n*reps/d/1e9; }
int main(int c,char**v){ int huge=c>1; size_t sizes[]={1<<20,8<<20,64<<20,192<<20,(size_t)1<<30,(size_t)4<<30};
  for(int k=0;k<6;k++){ size_t n=sizes[k]; char*b=mmap(0,n+(2<<20),PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0); b=(char*)(((size_t)b+(2<<20)-1)&~((size_t)(2<<20)-1));
    if(huge) madvise(b,n,MADV_HUGEPAGE);
    #pragma omp parallel for schedule(static) num_threads(4)
    for(size_t i=0;i<n;i+=4096) b[i]=i;
    int reps=(int)(((size_t)8<<30)/n); if(reps<1)reps=1;
    printf("%5zu MB:",n>>20); for(int t=1;t<=4;t++) printf(" %dt %.1f",t,rd(b,n,t,reps)); puts(" GB/s"); } }
