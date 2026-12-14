#include "q_tensor.h"
#include "q_ops.h"
#include "q_layers.h"
#include "q_autograd.h"
#include "q_optim.h"
#include "q_train.h"
#include "q_random.h"
#include <stdio.h>
#include <stdlib.h>

static float *randf(int n, unsigned seed) {
    float *a = (float *)malloc((size_t)n * sizeof(float));
    RNG r = rng_create(seed);
    for (int i = 0; i < n; i++) a[i] = rng_normal(&r);
    return a;
}
static void test_matmul(void) {
    printf("[smoke] matmul start\n"); fflush(stdout);
    int shA[2]={128,128}, shB[2]={128,128}, shC[2]={128,128};
    float *ra=randf(128*128,1), *rb=randf(128*128,2);
    Tensor *A=tensor_from_array(ra,2,shA), *B=tensor_from_array(rb,2,shB), *C=tensor_create(2,shC);
    tensor_matmul_ex(A,B,0,0,C);
    float s=0; for(int i=0;i<C->size;i++) s+=C->data[i];
    printf("[smoke] matmul sum=%.2f\n", s); fflush(stdout);
    tensor_free(A); tensor_free(B); tensor_free(C);
    free(ra); free(rb);
    printf("[smoke] matmul freed\n"); fflush(stdout);
}
static void test_step(void) {
    printf("[smoke] step start\n"); fflush(stdout);
    RNG rng = rng_create(12345);
    Layer **layers = (Layer **)malloc(sizeof(Layer *) * 3);
    layers[0]=linear_new(64,128,&rng,"W1");
    layers[1]=act_tanh_new();
    layers[2]=linear_new(128,1,&rng,"W2");
    Model m; m.layers=layers; m.nlayers=3; model_init(&m);
    Optimizer *o=optim_create(m.params,m.nparams,OPT_ADAM,1e-2f);
    int shx[2]={32,64}, shy[2]={32,1};
    float *X=randf(32*64,11), *Y=randf(32,22);
    Tensor *xt=tensor_from_array(X,2,shx), *yt=tensor_from_array(Y,2,shy);
    Var *vx=var_input(xt), *vy=var_input(yt);
    int ax[2]={0,1};
    for(int s=0;s<3;s++){
        Var *pred=model_forward(&m,vx);
        Var *diff=q_sub(pred,vy);
        Var *sq=q_mul(diff,diff);
        Var *l=q_mean(sq,ax,2);
        var_backward(l); optim_step(o); var_clear_graph(l);
        printf("[smoke] step %d done\n", s); fflush(stdout);
    }
    printf("[smoke] before optim_free\n"); fflush(stdout);
    optim_free(o);
    printf("[smoke] before var_free inputs\n"); fflush(stdout);
    var_free(vx); var_free(vy);
    printf("[smoke] before free_fn\n"); fflush(stdout);
    for(int i=0;i<m.nlayers;i++) m.layers[i]->free_fn(m.layers[i]);
    printf("[smoke] before free layers/params\n"); fflush(stdout);
    free(m.layers); free(m.params);
    printf("[smoke] before tensor_free\n"); fflush(stdout);
    tensor_free(xt); tensor_free(yt);
    printf("[smoke] before free X/Y\n"); fflush(stdout);
    free(X); free(Y);
    printf("[smoke] step freed\n"); fflush(stdout);
}
int main(void){
    test_matmul();
    test_step();
    printf("[smoke] ALL DONE\n"); fflush(stdout);
    return 0;
}
