/* P44 KAN dX 逐元素对拍 */
#include "q_tensor.h"
#include "q_autograd.h"
#include "q_ops.h"
#include "q_random.h"
#include <stdio.h>
#include <string.h>
#include <math.h>
static void fill_rng(Tensor *t, unsigned long long seed, float sc) {
    RNG r; rng_seed(&r, seed);
    for (int i = 0; i < t->size; i++) t->data[i] = rng_uniform_range(&r, -sc, sc);
}
static Tensor *dup_t(const Tensor *t) {
    Tensor *d = tensor_create(t->ndim, t->shape);
    memcpy(d->data, t->data, sizeof(float) * (size_t)t->size); return d;
}
int main(void) {
    int G = 5, k = 3, nb = G + k, ng = G + 2 * k + 1;
    static float grid[512]; int N = 2, in = 3, out = 2;   /* q_kan 约定 grid=[1,in,ng]：每特征一份 */
    for (int f = 0; f < in; f++) for (int i = 0; i < ng; i++) grid[f * ng + i] = -3.f + 6.f * i / (ng - 1);
    Tensor *X = tensor_create(2, (int[2]){N, in});  fill_rng(X, 31, 1.f);
    Tensor *Wt = tensor_create(3, (int[3]){out, in, nb}); fill_rng(Wt, 32, .5f);
    Tensor *Gr = tensor_create(2, (int[2]){N, out});  fill_rng(Gr, 33, 1.f);
    float gX[6], gW[60];
    {
        Var *vx = var_input(dup_t(X)), *vw = var_input(dup_t(Wt)), *vg = var_input(dup_t(Gr));
        int ax[2] = {0, 1};
        var_backward(q_sum(q_mul(q_kan(vx, vw, G, k, grid, ng), vg), ax, 2));
        memcpy(gX, vx->grad->data, sizeof(gX));
        memcpy(gW, vw->grad->data, sizeof(gW));
    }
    /* 前向重算 L（double 聚合） */
    
    
    double eps = 1e-3;
    for (int i = 0; i < N * in; i++) {
        float s = X->data[i];
        double lp = 0, lm = 0;
        X->data[i] = s + (float)eps;
        { Var *vx = var_input(dup_t(X)), *vw = var_input(dup_t(Wt));
          Var *o = q_kan(vx, vw, G, k, grid, ng);
          for (int q = 0; q < N * out; q++) lp += (double)o->data->data[q] * Gr->data[q]; }
        X->data[i] = s - (float)eps;
        { Var *vx = var_input(dup_t(X)), *vw = var_input(dup_t(Wt));
          Var *o = q_kan(vx, vw, G, k, grid, ng);
          for (int q = 0; q < N * out; q++) lm += (double)o->data->data[q] * Gr->data[q]; }
        X->data[i] = s;
        double fd = (lp - lm) / (2 * eps), an = gX[i];
        printf("i=%d x=%7.4f fd=%10.5f an=%10.5f rel=%.3g\n", i, s, fd, an,
               fabs(fd - an) / (fabs(an) > 1 ? fabs(an) : 1));
    }
    return 0;
}
