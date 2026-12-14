/* P43 细粒度误差分布：group_norm dA 与 kan dX 逐元素对拍 */
#include "q_tensor.h"
#include "q_autograd.h"
#include "q_ops.h"
#include "q_random.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

static void fill_rng(Tensor *t, unsigned long long seed, float scale) {
    RNG r; rng_seed(&r, seed);
    for (int i = 0; i < t->size; i++) t->data[i] = rng_uniform_range(&r, -scale, scale);
}
static Tensor *dup_t(const Tensor *t) {
    Tensor *d = tensor_create(t->ndim, t->shape);
    memcpy(d->data, t->data, sizeof(float) * (size_t)t->size); return d;
}
static double gn_loss(const Tensor *A, int G, const Tensor *gam, const Tensor *bet, const Tensor *g) {
    Var *va = var_input(dup_t(A)), *vg = var_input(dup_t(gam)), *vb = var_input(dup_t(bet));
    Var *o = q_group_norm(va, G, vg, vb, 1e-5f);
    double L = 0; for (int i = 0; i < o->data->size; i++) L += (double)o->data->data[i] * g->data[i];
    return L;
}
int main(void) {
    int N = 4, C = 8, G = 2, H = 5, Wd = 4, Cg = C / G, sp = H * Wd;
    Tensor *A = tensor_create(4, (int[4]){N, C, H, Wd}); fill_rng(A, 21, 1.f);
    Tensor *gam = tensor_create(1, (int[1]){C}); fill_rng(gam, 22, 1.f);
    Tensor *bet = tensor_create(1, (int[1]){C}); fill_rng(bet, 23, .5f);
    Tensor *Gr = tensor_create(4, (int[4]){N, C, H, Wd}); fill_rng(Gr, 24, 1.f);
    /* 解析 dA */
    { Var *va = var_input(dup_t(A)), *vg = var_input(dup_t(gam));
      Var *vb = var_input(dup_t(bet)), *vgg = var_input(dup_t(Gr));
      int ax[4] = {0,1,2,3};
      var_backward(q_sum(q_mul(q_group_norm(va, G, vg, vb, 1e-5f), vgg), ax, 4));
      static float gA[640]; memcpy(gA, va->grad->data, sizeof(gA));
      double eps = 1e-3;
      /* 打印前 2 个样本的 全 8 通道对比 */
      for (int n = 0; n < 2; n++) {
        printf("n=%d: (ci, fd, an, rel)\n", n);
        for (int ci = 0; ci < C; ci++) {
          int s = 2;
          int idx = ((n * C + ci) * sp) + s;
          float save = A->data[idx];
          A->data[idx] = save + (float)eps; double lp = gn_loss(A, G, gam, bet, Gr);
          A->data[idx] = save - (float)eps; double lm = gn_loss(A, G, gam, bet, Gr);
          A->data[idx] = save;
          double fd = (lp - lm) / (2 * eps), an = gA[idx];
          double sc = fabs(an) > 1 ? fabs(an) : 1;
          printf("  c%d fd=%9.5f an=%9.5f rel=%.3g grp=%d\n", ci, fd, an, fabs(fd - an) / sc, (ci * G) / C);
        }
      }
    }
    return 0;
}
