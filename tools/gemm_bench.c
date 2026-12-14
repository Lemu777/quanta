/* Quanta GEMM 性能基准（独立 harness，链接 libquanta）
 *
 * 用法：
 *   gcc -O3 -std=gnu11 -I<inc> gemm_bench.c -o gemm_bench -L<dir> -lquanta -Wl,-rpath,<dir> -lm -fopenmp
 *   OMP_NUM_THREADS=1 ./gemm_bench        # 单线程
 *   ./gemm_bench                          # 多线程（库按设备派发）
 *
 * 输出每行：tag m n k | GFLOPS | 所占理论峰值%  （理论峰值用 --peak 传入 GFLOP/s）
 * 末尾打印峰值 GFLOPS。
 */
#include "q_tensor.h"
#include "q_gemm.h"
#include "q_cpuinfo.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>

static double now_s(void){ struct timespec ts; clock_gettime(CLOCK_MONOTONIC,&ts); return (double)ts.tv_sec+(double)ts.tv_nsec*1e-9; }
static float rnd(void){ return ((float)rand()/RAND_MAX)*2.0f-1.0f; }
static void fill(Tensor *t){ for(long i=0;i<(long)t->shape[0]*t->shape[1];i++) t->data[i]=rnd(); }

typedef struct { int m,n,k; const char *tag; } Shape;
static Shape shapes[] = {
    {64,64,64,"sq64"},
    {128,128,128,"sq128"},
    {256,256,256,"sq256"},
    {512,512,512,"sq512"},
    {1024,1024,1024,"sq1024"},
    {2048,2048,2048,"sq2048"},
    {4096,4096,4096,"sq4096"},
    {512,4096,11008,"ffn_up"},
    {512,11008,4096,"ffn_down"},
    {1,4096,4096,"decode_logits"},
    {256,256,4096,"fatk_256x4096"},
    {4096,256,256,"tall_4096x256"},
    {0,0,0,NULL}
};

int main(int argc, char **argv) {
    double theory_peak=0;
    for (int i=1;i<argc;i++) if (!strcmp(argv[i],"--peak")) theory_peak=atof(argv[i+1]);
    q_device_print();
    double best=0;
    printf("\n%-16s %8s %8s %8s %14s %10s\n","tag","m","n","k","GFLOPS","%peak");
    for (int s=0;shapes[s].tag;s++){
        int m=shapes[s].m,n=shapes[s].n,k=shapes[s].k;
        int ash[2]={m,k},bsh[2]={k,n},csh[2]={m,n};
        Tensor *A=tensor_zeros(2,ash),*B=tensor_zeros(2,bsh),*C=tensor_zeros(2,csh);
        fill(A); fill(B);
        const int WARM=2,REP=5; double bst=1e30; long flop=2LL*m*n*k;
        for (int r=0;r<WARM+REP;r++){
            memset(C->data,0,(size_t)m*n*sizeof(float));
            double t0=now_s();
            q_gemm(A,0,B,0,1.0f,0.0f,C);
            double t1=now_s();
            double dt=t1-t0; if (r>=WARM && dt<bst) bst=dt;
        }
        double gf = bst>0 ? (double)flop/bst/1e9 : 0;
        if (gf>best) best=gf;
        printf("%-16s %8d %8d %8d %14.1f %9.1f\n",shapes[s].tag,m,n,k,gf,
               theory_peak>0?gf/theory_peak*100.0:0.0);
        tensor_free(A); tensor_free(B); tensor_free(C);
    }
    printf("\nBEST GFLOPS = %.1f", best);
    if (theory_peak>0) printf("  (%.1f%% of theory %.0f GFLOP/s)", best/theory_peak*100.0, theory_peak);
    printf("\n");
    return 0;
}
