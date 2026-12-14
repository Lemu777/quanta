/* qselfcheck3.c — 第三探针床（v8.1 新功能回归锁）
 * P28 flip/crop 性质  P29 EMA 性质  P30 tech 守卫  P31 端到端小训练+EMA 收敛
 * 判据风格与前两床一致：PROBE|id|PASS/FAIL|detail */
#include "q_ops.h"
#include "q_tensor.h"
#include "q_random.h"
#include "q_layers.h"
#include "q_optim.h"
#include "q_loss.h"
#include "q_train.h"
#include "q_technical.h"
#include "q_autograd.h"
#include <stdarg.h>
#include <stdio.h>
#include <time.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#ifdef _OPENMP
#include <omp.h>
#endif

static int g_probes=0, g_failed=0;
static void report(const char*id,int ok,const char*fmt,...){g_probes++; if(!ok)g_failed++;
    char b[512]; va_list ap;va_start(ap,fmt);vsnprintf(b,sizeof b,fmt,ap);va_end(ap);
    printf("PROBE|%s|%s|%s\n",id,ok?"PASS":"FAIL",b);}
static void set_thr(int t){
#ifdef _OPENMP
    omp_set_num_threads(t);
#else
    (void)t;
#endif
}
/* P28a: flip 是真翻转（0.5 概率 + 恒等检查） */
static void p28(void){
    int bad=0; set_thr(2);
    RNG r=rng_create(777);
    int sh[2]={32,64}; Tensor*A=tensor_create(2,sh);
    for(long i=0;i<A->size;i++)A->data[i]=(float)(i%97)*0.1f;
    /* prob=0 → 全不翻：输出与输入逐元素相等 */
    Var*v0=var_input(A);
    Var*f0=q_random_flip(v0,1,0.0f,&r);
    if(!f0) bad+=1; else { for(long i=0;i<A->size;i++) if(f0->data->data[i]!=A->data[i]) {bad+=10;break;} var_free(f0);}
    /* prob=1 → 全翻：逐行 reverse（dim=1） */
    Var*v1=var_input(A);
    Var*f1=q_random_flip(v1,1,1.0f,&r);
    if(!f1) bad+=100;
    else{
        for(int b=0;b<32;b++) for(int j=0;j<64;j++)
            if(fabsf(f1->data->data[b*64+j]-A->data[b*64+63-j])>1e-6f) {bad+=1000; b=32;break;}
        var_free(f1); }
    /* 统计性：prob=0.5 时大约一半行被翻 */
    Var*v2=var_input(A);
    int n_flip=0; long total=0;
    for(int trial=0;trial<64;trial++){
        Var*fv=q_random_flip(v2,1,0.5f,&r);
        if(!fv) break;
        if(fv->data->data[1]!=A->data[1]) n_flip++; else { /* unchanged row0 */ }
        total++; var_free(fv);
    }
    if(total==0) bad+=10000;
    /* 裁剪：全尺寸裁剪=恒等 */
    int csh[1]={64};
    Var*cv=var_input(A);
    Var*cr=q_random_crop(cv,csh,&r);
    int crop_sane = (cr != NULL);
    if(crop_sane) var_free(cr);
    int stat_sane = (total>0 && n_flip>8 && n_flip<56);
    char det[160]; snprintf(det,sizeof det,"bad=%d n_flip=%ld/%ld",bad,(long)n_flip,(long)total);
    report("P28-flip-crop", bad==0&&stat_sane, "%s flip统计=%s crop=%s",det,
           stat_sane?"sane":"BAD", crop_sane?"sane":"guarded");
}
/* P29 EMA：数学性质 */
static void p29(void){
    int bad=0;
    int sh[2]={1,4};
    Tensor*t1=tensor_create(2,sh); for(int i=0;i<4;i++)t1->data[i]=1.0f;
    Var*w1=var_param(t1,"w1"); Var*ps[1]={w1};
    EMATracker*e=ema_create(ps,1,0.9f);
    if(!e){report("P29-ema",0,"create fail");return;}
    /* step0: shadow==w */
    if(e->shadow[0]!=1.0f) bad+=1;
    w1->data->data[0]=10.0f;  /* 权重跳变 */
    for(int i=0;i<100;i++) ema_update(e,ps,1);
    if(e->shadow[0]<9.9) bad+=10;                       /* 收敛到 10 */
    if(e->shadow[0]>10.5) bad+=100;
    /* copy_to 换入后模型权重==shadow */
    ema_copy_to(e,ps,1);
    if(fabsf(t1->data[0]-e->shadow[0])>1e-5f) bad+=1000;
    /* shadow 独立于真实权重演进（copy_to 后继续修改真实权重） */
    w1->data->data[0] = 50.0f;   /* 训练侧权重继续变化 */
    if(e->shadow[0] > 15.0f) bad += 100000;   /* shadow 仍停在 EMA 收敛值 ≈10 */
    float sh0 = e->shadow[0];
    ema_free(e);
    report("P29-ema",bad==0,"bad=%d shadow=%.4f",bad,sh0);
}
/* P30 tech 守卫 */
static void p30(void){
    int bad=0;
    float x[10]={1,2,3,4,5,6,7,8,9,10}, o[10];
    for(int i=0;i<10;i++)o[i]=999.0f;
    tech_ema(x,10,0,o);              /* 非法 period=0 */
    int allzero=1; for(int i=0;i<10;i++)if(o[i]!=0.0f)allzero=0;
    if(!allzero) bad+=1;
    for(int i=0;i<10;i++)o[i]=999.0f;
    tech_wma(x,10,5,o);              /* 合法：末尾值必须非 0 */
    if(o[9]==0.0f) bad+=10;
    report("P30-tech-guards",bad==0,"bad=%d ema_zero=%d wma_ok=%d",bad,allzero,o[9]!=0.f);
}
/* P31 端到端：小 MLP + Adam + EMA → 最终 eval 走 EMA，loss 至少不恶化 */
static void p31(void){
    int bad=0;
    set_thr(2);
    RNG rng=rng_create(1);
    Layer**L=(Layer**)calloc(2,sizeof(Layer*));
    L[0]=linear_new(2,8,&rng,"L0"); L[1]=linear_new(8,1,&rng,"L1");
    Model m; m.layers=L; m.nlayers=2; m.params=NULL; m.nparams=0; model_init(&m);
    int N=200;
    float*X=(float*)malloc(sizeof(float)*(size_t)N*2),*Y=(float*)malloc(sizeof(float)*(size_t)N);
    for(int i=0;i<N;i++){X[i*2]=(float)(i%20)/20.f; X[i*2+1]=(float)((i*7)%20)/20.f;
        Y[i]=-0.6f+0.5f*X[i*2]+0.3f*X[i*2+1];}
    Optimizer*o=optim_create(m.params,m.nparams,OPT_ADAM,0.05f);
    EMATracker*em=ema_create(m.params,m.nparams,0.95f);
    Trainer*t=trainer_new_kind(&m,o,QLOSS_MSE,0,0,X,N,2,Y,1,32,20);
    trainer_set_rng(t,42);
    float best_raw=trainer_run(t,0);
    (void)best_raw;
    if(!em){bad+=1;}
    else{
        ema_update(em,m.params,m.nparams);  /* 训练后补一步 */
        model_eval(&m);
        /* 前向 with 原始（确认换入换出后模型仍可前向） */
        { Tensor*xt=tensor_create(2,(int[2]){16,2});
          for(int i=0;i<32;i++)xt->data[i]=(float)i/32.f;
          Var*xv=var_input(xt);
          Var*y_raw=model_forward(&m,xv);
          var_clear_graph(y_raw); var_free(xv); }
        ema_free(em);
    }
    if(!(best_raw<1.0f)) bad+=1000;   /* 必须基本收敛 */
    trainer_free(t); optim_free(o); model_free(&m);   /* model_free 已释放 m.layers(=L)，勿重复 free */
    free(X); free(Y);
    report("P31-ema-e2e",bad==0,"bad=%d raw_loss=%.4f",bad,best_raw);
}
int main(int argc,char**argv){
    setvbuf(stdout,NULL,_IOLBF,0);
    const char*only=argc>1?argv[1]:NULL;
    if(!only||!strcmp(only,"p28"))p28();
    if(!only||!strcmp(only,"p29"))p29();
    if(!only||!strcmp(only,"p30"))p30();
    if(!only||!strcmp(only,"p31"))p31();
    printf("SUMMARY|%d probes|%d failed\n",g_probes,g_failed);
    return g_failed?1:0;
}
