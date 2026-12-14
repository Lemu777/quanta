/* Quanta GEMM 正确性 / 零回归对拍台（独立 harness，链接 libquanta）
 *
 * 用法：
 *   gcc -O3 -std=gnu11 -I<inc> verify_gemm.c -o verify_gemm -L<dir> -lquanta -Wl,-rpath,<dir> -lm -fopenmp
 *   ./verify_gemm dump  <orig_lib>  golden.dat     # 用某 lib 计算并落盘 golden
 *   ./verify_gemm check <opt_lib>   golden.dat     # 用优化 lib 计算，对 naive + golden 对拍
 *
 * 电池覆盖：方阵核心路径、Transformer FFN 宽/高矩阵、重尾形状、转置组合、α/β 通用路径。
 * 对拍判据（fp32 累加顺序差异）：max_abs_err<2.0 且 max_rel_err<1e-3 视为一致。
 */
#include "q_tensor.h"
#include "q_gemm.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

/* 确定性 LCG，避免 rand() 跨平台/跨编译差异 */
static unsigned long g_seed = 0x9e3779b9u;
static float lcg(void) {
    g_seed = g_seed * 6364136223846793005u + 1442695040888963407u;
    unsigned long bits = (g_seed >> 40) & 0xffffff; /* 24-bit */
    return (float)bits / 16777216.0f * 2.0f - 1.0f;  /* [-1,1] */
}

typedef struct {
    int m, n, k, tA, tB;
    float alpha, beta;
    const char *tag;
} Case;

/* 全部 naive 可行（m*n*k 可控），同时覆盖各代码路径 */
static Case cases[] = {
    /* 方阵核心路径 */
    {64,64,64,0,0,1,0,"sq64"},
    {128,128,128,0,0,1,0,"sq128"},
    {256,256,256,0,0,1,0,"sq256"},
    {320,320,320,0,0,1,0,"sq320"},
    {512,512,512,0,0,1,0,"sq512"},
    {768,768,768,0,0,1,0,"sq768"},
    {1024,1024,1024,0,0,1,0,"sq1024"},
    /* FFN 宽 N（nc=4096 宽矩阵路径，K 缩短以便 naive 可行） */
    {512,4096,256,0,0,1,0,"ffn_wide_M512"},
    {1,4096,256,0,0,1,0,"ffn_wide_M1"},
    {256,4096,512,0,0,1,0,"ffn_wide_M256"},
    /* FFN 高 M（mc 路径） */
    {4096,256,256,0,0,1,0,"ffn_tall_N256"},
    {4096,64,256,0,0,1,0,"ffn_tall_N64"},
    /* 重尾：非 16 倍数，强制行列尾标量回退 */
    {7,13,5,0,0,1,0,"tail_7x13x5"},
    {17,17,17,0,0,1,0,"tail_17x17x17"},
    {100,100,100,0,0,1,0,"tail_100x100x100"},
    {33,200,64,0,0,1,0,"tail_33x200x64"},
    {200,33,64,0,0,1,0,"tail_200x33x64"},
    {100,7,64,0,0,1,0,"tail_100x7x64"},
    /* 转置组合 */
    {256,256,256,1,0,1,0,"tA_256"},
    {256,256,256,0,1,1,0,"tB_256"},
    {256,256,256,1,1,1,0,"tAB_256"},
    {100,100,100,1,1,1,0,"tAB_100"},
    /* α/β 通用路径（含累加 beta=1、覆盖 beta=0、负 α） */
    {512,512,512,0,0,0.5f,0.25f,"ab_half"},
    {256,256,256,0,0,2.0f,0.0f,"ab_2_0"},
    {128,128,128,0,0,-1.0f,1.0f,"ab_neg_acc"},
    {256,256,256,0,0,1.0f,1.0f,"ab_acc1"},
    {0,0,0,0,0,0,0,NULL}
};

/* 朴素参考（支持转置 + α/β），顺序累加 fp32 */
static void naive(const Case *c, const float *A, const float *B, float *C) {
    int m=c->m, n=c->n, k=c->k, tA=c->tA, tB=c->tB;
    for (int i=0;i<m;i++) for (int j=0;j<n;j++) {
        float s = 0.0f;
        for (int p=0;p<k;p++) {
            float av = tA==0 ? A[(size_t)i*k+p] : A[(size_t)p*m+i];
            float bv = tB==0 ? B[(size_t)p*n+j] : B[(size_t)j*k+p];
            s += av*bv;
        }
        long idx=(size_t)i*n+j;
        C[idx] = c->alpha*s + c->beta*C[idx];
    }
}

static Tensor *mkA(const Case *c){ int sh[2]; if(c->tA==0){sh[0]=c->m;sh[1]=c->k;}else{sh[0]=c->k;sh[1]=c->m;} return tensor_zeros(2,sh); }
static Tensor *mkB(const Case *c){ int sh[2]; if(c->tB==0){sh[0]=c->k;sh[1]=c->n;}else{sh[0]=c->n;sh[1]=c->k;} return tensor_zeros(2,sh); }

int main(int argc, char **argv) {
    if (argc < 4) { fprintf(stderr,"usage: %s dump|check <libpath> golden.dat\n", argv[0]); return 2; }
    const char *mode = argv[1];
    (void)argv[2]; /* lib via rpath at link time */
    const char *gpath = argv[3];

    if (!strcmp(mode,"dump")) {
        FILE *f = fopen(gpath,"w");
        if (!f) { perror("fopen golden"); return 1; }
        for (int s=0; cases[s].tag; s++) {
            Case *c=&cases[s];
            Tensor *A=mkA(c), *B=mkB(c); int csh[2]={c->m,c->n}; Tensor *C=tensor_zeros(2,csh);
            for (long i=0;i<(long)A->shape[0]*A->shape[1];i++) A->data[i]=lcg();
            for (long i=0;i<(long)B->shape[0]*B->shape[1];i++) B->data[i]=lcg();
            for (long i=0;i<(long)c->m*c->n;i++) C->data[i]=lcg(); /* beta 初始 */
            q_gemm(A,c->tA,B,c->tB,c->alpha,c->beta,C);
            long mn=(long)c->m*c->n;
            fprintf(f,"# %s\n", c->tag);
            fprintf(f,"%d %d %d %d %d %.6g %.6g %ld\n", c->m,c->n,c->k,c->tA,c->tB,c->alpha,c->beta,mn);
            for (long i=0;i<mn;i++) fprintf(f,"%.8g%c", C->data[i], (i%16==15)?'\n':' ');
            fprintf(f,"\n");
            tensor_free(A); tensor_free(B); tensor_free(C);
        }
        fclose(f);
        printf("dumped golden -> %s (%d cases)\n", gpath, (int)(sizeof(cases)/sizeof(cases[0])-1));
        return 0;
    }

    if (!strcmp(mode,"check")) {
        FILE *f = fopen(gpath,"r");
        if (!f) { perror("fopen golden"); return 1; }
        int fail=0, total=0;
        char hdr[256];
        for (int s=0; cases[s].tag; s++) {
            Case *c=&cases[s];
            Tensor *A=mkA(c), *B=mkB(c); int csh[2]={c->m,c->n}; Tensor *C=tensor_zeros(2,csh);
            Tensor *Cref=tensor_zeros(2,csh);
            for (long i=0;i<(long)A->shape[0]*A->shape[1];i++) A->data[i]=lcg();
            for (long i=0;i<(long)B->shape[0]*B->shape[1];i++) B->data[i]=lcg();
            for (long i=0;i<(long)c->m*c->n;i++) { C->data[i]=lcg(); Cref->data[i]=C->data[i]; } /* 同初始 */
            q_gemm(A,c->tA,B,c->tB,c->alpha,c->beta,C);
            naive(c,A->data,B->data,Cref->data);
            /* 对 naive */
            long mn=(long)c->m*c->n; float maxabs=0,maxrel=0;
            for (long i=0;i<mn;i++) {
                float d=fabsf(C->data[i]-Cref->data[i]);
                float denom=fabsf(Cref->data[i])>1e-6f?fabsf(Cref->data[i]):1e-6f;
                if (d>maxabs) maxabs=d;
                float r=d/denom; if (r>maxrel) maxrel=r;
            }
            /* 对 golden */
            int gm,cgn,gk,gtA,gtB; float ga,gb; long gmn;
            char gline[1024];
            while (fgets(gline,sizeof gline,f)) {
                char *p=gline; while (*p==' '||*p=='\t'||*p=='\n'||*p=='\r') p++;
                if (*p=='\0' || *p=='#') continue;   /* 跳过空行与 # 注释 */
                break;
            }
            if (sscanf(gline,"%d %d %d %d %d %f %f %ld",&gm,&cgn,&gk,&gtA,&gtB,&ga,&gb,&gmn)!=8) { fprintf(stderr,"golden parse fail: %s\n", gline); return 1; }
            float gmax=0,grel=0;
            for (long i=0;i<gmn;i++) {
                float gv; if (fscanf(f,"%f",&gv)!=1){fprintf(stderr,"golden val EOF\n");return 1;}
                float d=fabsf(C->data[i]-gv);
                float denom=fabsf(gv)>1e-6f?fabsf(gv):1e-6f;
                if (d>gmax) gmax=d;
                float r=d/denom; if (r>grel) grel=r;
            }
            total++;
            /* 容差以绝对误差为准：fp32 累加顺序差异量级 ~1e-5；近零元素相对误差无意义。
             * 权威零回归判据是 golden（对原始 lib 输出，abs ~1e-7）。 */
            int naive_ok = (maxabs<1e-4f);
            int gold_ok  = (gmax<1e-4f);
            if (!naive_ok || !gold_ok) fail++;
            printf("%-16s naive[abs=%.2e rel=%.2e %s] golden[abs=%.2e rel=%.2e %s] %s\n",
                   c->tag, maxabs,maxrel,naive_ok?"ok":"BAD",
                   gmax,grel,gold_ok?"ok":"BAD",
                   (naive_ok&&gold_ok)?"PASS":"FAIL");
            tensor_free(A); tensor_free(B); tensor_free(C); tensor_free(Cref);
        }
        fclose(f);
        printf("\nCORRECTNESS: %d/%d cases PASS\n", total-fail, total);
        if (fail) { printf("RESULT: FAIL (%d 失败)\n", fail); return 1; }
        printf("RESULT: ALL PASS\n");
        return 0;
    }
    fprintf(stderr,"unknown mode %s\n", mode); return 2;
}
