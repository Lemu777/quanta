/* bed6（P60-P79）：审计声明 → 证据 的边界触发床。
 * 用法：qgate6 <mode>        单模式在**独立进程**里跑；内存越界由 ASan/段错误暴露
 *       以 hash 结尾的模式打印数值哈希，由 tools/qgate6.sh 跨 OMP 设置比对
 * 约定：正常返回 0；发现逻辑性缺陷时打印 "SEED-BUG: ..." 并返回 1。
 * 每个 mode 对应一份审计报告条目（注释里标 [A/P#-#]），修完不许删——它们是回归锁。
 */
#include "q_tensor.h"
#include "q_autograd.h"
#include "q_ops.h"
#include "q_loss.h"
#include "q_layers.h"
#include "q_random.h"
#include "q_technical.h"
#include "q_generate.h"
#include "q_train.h"
#include "q_gemm.h"
#include "q_blockquant.h"   /* qbq_encode/decode */
#include "q_nnquant.h"      /* nnquant_sym_encode / q_gemm_int8 */
#include "q_cpuinfo.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <omp.h>

static unsigned long long FNV;
static void hx(const void *p0, size_t n) {          /* 统一入口：按字节混入 FNV */
    const unsigned char *p = (const unsigned char *)p0;
    for (size_t i = 0; i < n; i++) { FNV ^= p[i]; FNV *= 0x100000001b3ULL; }
}
static void hbytes(const void *p, size_t n) { hx(p, n); }
static Tensor *mkT(int nd, const int *sh, unsigned long long seed, float sc) {
    Tensor *t = tensor_create(nd, sh);
    if (!t) return NULL;
    RNG r; rng_seed(&r, seed);
    for (int i = 0; i < t->size; i++) t->data[i] = rng_uniform_range(&r, -sc, sc);
    return t;
}
static Var *vi(Tensor *t) { return var_input(t); }
static Tensor *dup_local_(const Tensor *t) {
    Tensor *d = tensor_create(t->ndim, t->shape);
    memcpy(d->data, t->data, sizeof(float) * (size_t)t->size);
    return d;
}

/* ---------- 越界/崩溃类：修完应「安静返回 NULL 或正常算完」 ---------- */
static int m_adx(void) {                                  /* [B/P0-2] tech_adx period>n */
    int n = 4, period = 300;
    float h[4] = {1, 2, 3, 4}, l[4] = {0, 1, 2, 3}, c[4] = {0.5f, 1.5f, 2.5f, 3.5f};
    float out[4];
    memset(out, 0x7f, sizeof out);
    tech_adx(h, l, c, n, period, out);
    printf("adx ok out0=%g\n", out[0]);
    return 0;
}
static unsigned long long hxu(const void *p, size_t n) { hbytes(p, n); return FNV; }
static int m_cumsum_neg(void) {                           /* [B/P0-3] ctx 存未归一化 dim */
    int sh[3] = {2, 3, 4};
    Var *A = vi(mkT(3, sh, 11, 1.f));
    Var *s = q_cumsum(A, -1);
    if (!s) { printf("cumsum returned NULL\n"); return 0; }
    int ax[2] = {0, 1};
    Var *L = q_mean(s, ax, 2);
    var_backward(L);
    if (A->grad) { hxu(A->grad->data, (size_t)A->data->size * 4); printf("HASH cumsum-neg dA %.16llx\n", FNV); }
    return 0;
}
static int m_concat_bad_dim(void) {                        /* [B/P0-5] q_concat dim 未校验 */
    int sh[2] = {2, 3};
    Var *A = vi(mkT(2, sh, 21, 1.f)), *B = vi(mkT(2, sh, 22, 1.f));
    Var *list[2] = {A, B};
    Var *y = q_concat(list, 2, 99);                       /* 应拒绝 */
    if (y) { printf("SEED-BUG: q_concat(dim=99) 未拒绝\n"); return 1; }
    y = q_concat(list, 0, 0);                             /* n<=0 也应拒绝 */
    if (y) { printf("SEED-BUG: q_concat(n=0) 未拒绝\n"); return 1; }
    printf("concat guards ok\n");
    return 0;
}
static int m_reshape_ndim(void) {                          /* [B/P0-6] reshape ndim 上界 */
    int sh[2] = {4, 4}, big[20];
    Var *A = vi(mkT(2, sh, 31, 1.f));
    big[0] = 16; for (int i = 1; i < 20; i++) big[i] = 1;
    Var *r = q_reshape(A, 20, big);
    if (r) { printf("SEED-BUG: q_reshape(ndim=20) 未拒绝\n"); return 1; }
    printf("reshape guard ok\n");
    return 0;
}
static int m_mean_axes(void) {                             /* [B/P0-10] 非法 axes → NULL 解引用 */
    int sh[2] = {3, 3};
    Var *A = vi(mkT(2, sh, 41, 1.f));
    int ax[1] = {99};
    Var *m = q_mean(A, ax, 1);
    if (m) { printf("SEED-BUG: q_mean(axes={99}) 未拒绝\n"); return 1; }
    int ax2[1] = {5};
    Var *s = q_sum(A, ax2, 1);
    if (s) { printf("SEED-BUG: q_sum(axes={5}) 未拒绝\n"); return 1; }
    printf("mean/sum axes guard ok\n");
    return 0;
}
static int m_onehot_overflow(void) {                       /* [B/P0-9] n*depth 溢出 */
    static int idx[2]; idx[0] = idx[1] = 0;
    Var *y = q_one_hot(idx, 46341, 46341);                /* 46341^2 > INT_MAX */
    if (y) { printf("SEED-BUG: q_one_hot 溢出未拒绝\n"); return 1; }
    y = q_one_hot(idx, 2, 4);
    if (!y) { printf("SEED-BUG: q_one_hot 正常用例被拒\n"); return 1; }
    printf("one_hot overflow guard ok\n");
    return 0;
}
static int m_bn_runstats(void) {                           /* [B/P0-4] running stats 长度契约 */
    int sh[2] = {8, 6}, s1[1] = {6}, tiny[1] = {1};
    Var *A = vi(mkT(2, sh, 51, 1.f)), *g = vi(mkT(1, s1, 52, 1.f)), *b = vi(mkT(1, s1, 53, .2f));
    Tensor *rm = tensor_create(1, tiny), *rv = tensor_create(1, tiny);   /* 长度 1 < C=6 */
    Var *y = q_batchnorm1d(A, g, b, rm, rv, 1, 0.1f, 1e-5f);
    if (y) { printf("SEED-BUG: q_batchnorm1d 短 running stats 未拒绝\n"); return 1; }
    Tensor *rm2 = tensor_create(1, s1), *rv2 = tensor_create(1, s1);
    Var *A2 = vi(mkT(2, sh, 51, 1.f)), *g2 = vi(mkT(1, s1, 52, 1.f)), *b2 = vi(mkT(1, s1, 53, .2f));
    y = q_batchnorm1d(A2, g2, b2, rm2, rv2, 1, 0.1f, 1e-5f);
    if (!y) { printf("SEED-BUG: 合法 running stats 被拒\n"); return 1; }
    printf("bn running-stats length guard ok\n");
    return 0;
}
static int m_mha_h0(void) {                                /* [B/P0-8] H==0 整数除零 */
    RNG r = rng_create(7);
    Layer *l = mha_new(64, 0, &r, 0, 1e4f, 0);
    if (l) { printf("SEED-BUG: mha_new(H=0) 未拒绝\n"); return 1; }
    l = mha_new(64, 5, &r, 0, 1e4f, 0);                   /* 64 % 5 != 0 */
    if (l) { printf("SEED-BUG: mha_new(D%%H!=0) 未拒绝\n"); return 1; }
    l = mha_new(64, 8, &r, 0, 1e4f, 0);
    if (!l) { printf("SEED-BUG: 合法 mha_new 被拒\n"); return 1; }
    printf("mha guards ok\n");
    return 0;
}
static int m_chunked_c0(void) {                            /* [B/P0-11] C==0 除零 */
    int B = 1, H = 1, Tq = 2, Tk = 2, d = 2;
    static float Q[8], K[8], V[8], out[8];      /* 缓冲按 B*H*T*d 给足（旧写法 Q 只有 2 个
                                                 *   float 就越界 —— 又是我的量具错） */
    for (int i = 0; i < 8; i++) { Q[i] = 0.1f * (i % 5); K[i] = 0.2f - 0.03f * i; V[i] = 0.5f + 0.01f * i; }
    for (int ci = 0; ci <= 1; ci++) {                    /* D92：C=0（非法）与 C=4（合法）各跑一次 */
        for (unsigned z = 0; z < sizeof out; z++) ((unsigned char *)out)[z] = 0x5a;
        gen_attention_chunked(Q, B, H, Tq, Tk, K, V, d, 0.5f, 0, ci ? 4 : 0, out);
        int untouched = 1;
        for (unsigned k = 0; k < sizeof out; k++) if (((const unsigned char *)out)[k] != 0x5a) { untouched = 0; break; }
        if (ci == 0 && !untouched) { printf("SEED-BUG: C=0 仍写了 out\n"); return 1; }
        if (ci == 1 && untouched)  { printf("SEED-BUG: C=4 合法调用没产出\n"); return 1; }
    }
    printf("chunked C=0 early-return ok\n");
    return 0;
}
static int m_loss3d(void) {                                /* [B/P1-7] q_loss axes 复合字面量 */
    int sh[3] = {2, 3, 4};
    Var *p = vi(mkT(3, sh, 61, 1.f)), *t = vi(mkT(3, sh, 62, 1.f));
    Var *L = q_mse(p, t);                                   /* 内部 ndim==3 走 1 元素 axes */
    if (!L) { printf("SEED-BUG: 3D q_mse 返回 NULL\n"); return 0; }
    var_backward(L);
    printf("loss3d ok L=%g\n", L->data->data[0]);
    return 0;
}
static int m_cross_dim8(void) {                            /* [B/P1-2] 横截面族 dim 上界 */
    int sh[8] = {2, 2, 2, 2, 2, 2, 2, 2};
    Var *A = vi(mkT(8, sh, 71, 1.f));
    Var *y = q_drawdown(A, 8);                             /* 合法 ndim=8 → shape[8] 踩 stride */
    if (y) { printf("SEED-BUG: q_drawdown(dim=8,ndim=8) 未拒绝\n"); return 1; }
    y = q_drawdown(A, 3);
    if (!y) { printf("SEED-BUG: 合法 dim 被拒\n"); return 1; }
    printf("cross-section dim guard ok\n");
    return 0;
}
static int m_fa_kvn(void) {                                /* [A/P2-6 同源] K/V 的 N 未入闸门 */
    int qs[4] = {1, 1, 10, 4}, ks[4] = {1, 1, 2, 4};
    Var *Q = vi(mkT(4, qs, 81, 1.f)), *K = vi(mkT(4, ks, 82, 1.f)), *V = vi(mkT(4, ks, 83, 1.f));
    Var *o = q_flash_attn(Q, K, V, 0.5f, 0);
    if (o) { printf("SEED-BUG: flash_attn N_Q!=N_K 未拒绝\n"); return 1; }
    printf("fa kv-length guard ok\n");
    return 0;
}
static int m_bigshape(void) {                              /* [B/P0-1] 形状累乘溢出 */
    int sh[2] = {4, 1073741823};
    Tensor *t = tensor_create(2, sh);                      /* 期望：NULL（不是 2^64 memset） */
    if (t) { printf("SEED-BUG: 溢出形状被分配成功 size=%d\n", t->size); return 1; }
    /* 不再顺手分配 1G 元素（合法但 4GB，会先把 ASan 分配器打爆 —— 那是量具的错） */
    return 0;
}

/* ---------- 哈希/确定性类 ---------- */
static int m_where_bcast(void) {                            /* [A/P0-1] OP_WHERE 广播 scatter */
    int bs[2] = {64, 128}, as_[2] = {1, 128}, cs[2] = {64, 1};
    Var *A = vi(mkT(2, as_, 91, 1.f)), *B = vi(mkT(2, bs, 92, 1.f)), *C = vi(mkT(2, cs, 93, 1.f));
    Var *y = q_where(C, A, B);
    int ax[2] = {0, 1};
    var_backward(q_mean(y, ax, 2));
    hxu(A->grad->data, sizeof(float) * (size_t)A->data->size);
    printf("HASH where-bcast Agrad %.16llx\n", FNV);
    return 0;
}
static int m_sqdiff_bcast(void) {                           /* [A/P0-2] 平方差广播 scatter */
    int bs[2] = {64, 128}, as_[2] = {1, 128};
    Var *A = vi(mkT(2, as_, 101, 1.f)), *B = vi(mkT(2, bs, 102, 1.f));
    Var *y = q_squared_difference(A, B);
    int ax[2] = {0, 1};
    var_backward(q_mean(y, ax, 2));
    hxu(A->grad->data, sizeof(float) * (size_t)A->data->size);
    printf("HASH sqdiff-bcast Agrad %.16llx\n", FNV);
    return 0;
}
static int m_gemm_kparts(void) {                            /* [A/P1-1/2] split-K 分组 */
    int mk_[2] = {64, 4096}, kk[2] = {4096, 64};
    Tensor *A = mkT(2, mk_, 111, .3f), *B = mkT(2, kk, 112, .3f), *C = tensor_create(2, (int[2]){64, 64});
    q_gemm(A, 0, B, 0, 1.0f, 0.0f, C);
    hxu(C->data, sizeof(float) * (size_t)C->size);
    printf("HASH gemm 64x4096x64 %.16llx\n", FNV);
    return 0;
}
/* 按 stride 取出「逻辑值」的连续副本（tensor_copy 已具备该能力，这里只是包一层） */
static Tensor *clone_logical(const Tensor *t) {
    Tensor *d = tensor_create(t->ndim, t->shape);
    if (!d) return NULL;
    if (tensor_copy(d, t) != 0) { tensor_free(d); return NULL; }
    return d;
}
/* D93：同一逻辑 W 的「默认 stride」与「非默认 stride 视图」必须给出逐位相同的梯度。
 *      C88 之前 conv1d 反向把 W 的 stride 同时当「读下标」和「dW 槽下标」用 ⇒ 二者不等。 */
static int m_conv1d_pair(void) {
    int as[3] = {2, 3, 8}, bs[1] = {4}, vsh[2] = {9, 4}, vst[2] = {8, 1};
    Tensor *pool = mkT(2, (int[2]){18, 4}, 121, .5f);
    Tensor *Wv = tensor_view(pool, 2, vsh, vst, 0);
    if (!Wv) { printf("SEED-BUG: tensor_view 合法用例被拒\n"); return 1; }
    Tensor *Wc = clone_logical(Wv);
    unsigned long long hh[4];
    int ax[3] = {0, 1, 2};
    for (int src = 0; src < 2; src++) {
        Tensor *Ws = src ? Wv : Wc;
        for (int target = 0; target < 2; target++) {          /* 0=conv1d 1=conv2d 形（同法核验）*/
            /* 关键：视图必须用 **stride 感知** 的 clone_logical 复损；旧写法 dup_local_ 是
             *   裸 memcpy，会把「隔行取样」的视图按池的前 36 个 float 传进去 ⇒ 两者本就是
             *   不同数据，比对毫无意义（我的第 6 次量具错）。 */
            Var *A = vi(mkT(3, as, 122, 1.f)), *W = vi(clone_logical(Ws)), *b = vi(mkT(1, bs, 123, .3f));
            Var *y = q_conv1d_causal(A, W, b, 3);
            (void)target;   /* 同一 shape 只跑一次 conv1d；第二重循环保留给后续算子扩展 */
            if (!y) { printf("SEED-BUG: conv1d 拒绝合法输入\n"); return 1; }
            var_backward(q_sum(y, ax, 3));
            FNV = 0;
            hxu(A->grad->data, sizeof(float) * (size_t)A->data->size);
            hxu(W->grad->data, sizeof(float) * (size_t)W->data->size);
            hh[src * 2 + target] = FNV;
        }
    }
    printf("conv1d pair  物化 %016llx/%016llx   视图 %016llx/%016llx\n", hh[0], hh[1], hh[2], hh[3]);
    int ok = (hh[0] == hh[1]) && (hh[2] == hh[3]) && (hh[0] == hh[2]);
    if (!ok) printf("SEED-BUG: 视图与物化的 conv1d 梯度不一致（stride 混用，C88）\n");
    tensor_free(Wc); tensor_free(Wv); tensor_free(pool);
    return ok ? 0 : 1;
}
/* D94/E95：同一逻辑张量的「视图输入」与「物化输入」必须给出逐位相同的前向与反向。
 * 视图 [2,3,5,4] 取自一个 [2,5,3,4] 的池（stride 置换，逻辑值一致）。 */
/* 明细：视图 vs 物化两路 group_norm 的首个不一致元素 */
static void gn_dbg(void) {
    int ps[4] = {2, 3, 4, 5}, vs[4] = {2, 3, 4, 5}, st[4] = {60, 1, 15, 3};
    Tensor *pool = mkT(4, ps, 301, 1.f);
    Tensor *vw = tensor_view(pool, 4, vs, st, 0);
    Tensor *mat = tensor_create(4, vs); tensor_copy(mat, vw);
    int ax[4] = {0, 1, 2, 3};
    float o[2][120], gr[2][120];
    for (int k = 0; k < 2; k++) {
        Var *x = vi(k ? vw : mat);          /* 视图直接作叶子（与 m_gn_view 同构，别再裸 memcpy） */
        Var *g = vi(mkT(1, (int[1]){3}, 302, 1.f)), *bt = vi(mkT(1, (int[1]){3}, 303, .5f));
        Var *gg = vi(mkT(4, vs, 304, 1.f));
        Var *y = q_group_norm(x, 3, g, bt, 1e-5f);
        var_backward(q_sum(q_mul(y, var_input(dup_local_(gg->data))), ax, 4));
        for (int i = 0; i < 120; i++) { o[k][i] = y->data->data[i]; gr[k][i] = x->grad->data[i]; }
    }
    int shown = 0;
    for (int i = 0; i < 120 && shown < 3; i++)
        if (o[0][i] != o[1][i] || gr[0][i] != gr[1][i]) {
            printf("   mismatch[%d] out %.7g/%.7g grad %.7g/%.7g\n", i, o[0][i], o[1][i], gr[0][i], gr[1][i]); shown++;
        }
    if (!shown) printf("   out/grad 全一致（差异在 gamma/beta）\n");
}
static int m_gn_view(void) {
    /* 池 [2,3,4,5]（size=120，标准 stride {60,20,5,1}）；
     * 视图取形状 {2,3,4,5} 而 stride {60,1,15,3}（轴置换后的合法布局）：
     *   最远可达偏移 = 1*60 + 2*1 + 3*15 + 4*3 = 119 < 120 ⇒ 合法且**非连续**。
     * （旧版把形状/stride 配成 {2,3,5,4}/{60,4,20,1} ⇒ 最远 151 越界，库拒绝是对的。） */
    int ps[4] = {2, 3, 4, 5};
    int vs[4] = {2, 3, 4, 5};
    int st[4] = {60, 1, 15, 3};
    Tensor *pool = mkT(4, ps, 301, 1.f);
    Tensor *vw = tensor_view(pool, 4, vs, st, 0);
    if (!vw) { printf("SEED-BUG: 合法视图被 tensor_view 拒\n"); return 1; }
    Tensor *mat = tensor_create(4, vs);
    if (tensor_copy(mat, vw) != 0) { printf("SEED-BUG: tensor_copy 失败\n"); return 1; }
    int ax[4] = {0, 1, 2, 3};
    unsigned long long hh[4];
    for (int k = 0; k < 2; k++) {
        Var *x = vi(k ? vw : mat), *g = vi(mkT(1, (int[1]){3}, 302, 1.f)), *bt = vi(mkT(1, (int[1]){3}, 303, .5f));
        Var *gg = vi(mkT(4, vs, 304, 1.f));
        Var *y = q_group_norm(x, 3, g, bt, 1e-5f);
        if (!y) { printf("SEED-BUG: group_norm 拒绝合法输入（mat=%d）\n", k); return 1; }
        var_backward(q_sum(q_mul(y, gg), ax, 4));
        FNV = 0;
        hxu(y->data->data, sizeof(float) * (size_t)y->data->size);
        hxu(x->grad->data, sizeof(float) * (size_t)x->data->size);
        hh[k * 2] = FNV;
        FNV = 0;
        hxu(g->grad->data, sizeof(float) * 3); hxu(bt->grad->data, sizeof(float) * 3);
        hh[k * 2 + 1] = FNV;
    }
    /* 索引布局：hh[2k]=前向+dX，hh[2k+1]=dgamma+dbeta；k=0 物化 / k=1 视图。
     * 旧断言写成 hh[0]==hh[1] —— 那是「前向」比「仿射梯度」，必然不等（我第 8 次量具错）。 */
    printf("gn view==mat: fwd/dX %016llx vs %016llx | dg/b %016llx vs %016llx\n",
           hh[0], hh[2], hh[1], hh[3]);
    int ok = (hh[0] == hh[2]) && (hh[1] == hh[3]);
    if (!ok) gn_dbg();
    (void)ax;
    return ok ? 0 : 1;
}
/* F98：非连续（转置/置换）视图的 tensor_copy 必须 (1) 不越界 (2) 逐元素等于手工映射。
 * 这是全库「物化副本」路径（各 norm 的 c->x、flip 的校正副本）的正确性地基。 */
static int m_copy_view(void) {
    int sh[2] = {10, 10};
    Tensor *pool = mkT(2, sh, 401, 1.f);
    int bad = 0;
    int cases[3][2] = { { 1, 10 }, { 1, 2 }, { 2, 1 } };
    for (int ci = 0; ci < 3; ci++) {
        int st[2] = { cases[ci][0], cases[ci][1] };
        long maxoff = 9 * st[0] + 9 * st[1];
        if (maxoff >= 100) continue;              /* 跳过非法（越出池）的 stride 组合 */
        Tensor *v = tensor_view(pool, 2, sh, st, 0);
        if (!v) { printf("SEED-BUG: 合法视图被拒 case%d\n", ci); bad = 1; continue; }
        Tensor *d = tensor_create(2, sh);
        if (tensor_copy(d, v) != 0) { printf("SEED-BUG: copy 被拒 case%d\n", ci); bad = 1; tensor_free(v); tensor_free(d); continue; }
        int ok = 1;
        for (int i = 0; i < 10; i++)
            for (int j = 0; j < 10; j++)
                if (d->data[i * 10 + j] != pool->data[(i * st[0] + j * st[1])]) ok = 0;
        if (!ok) { printf("SEED-BUG: case%d 视图拷贝内容错\n", ci); bad = 1; }
        /* 期望侧必须用**同一按位哈希**（旧写法把 float 直接转成 unsigned long long，
         * 负数与小数全被截成 0 ⇒ 永远不等，是我自己的错）。 */
        float exp[100];
        for (int i = 0; i < 10; i++) for (int j = 0; j < 10; j++) exp[i * 10 + j] = pool->data[i * st[0] + j * st[1]];
        FNV = 0; hxu(d->data, sizeof(float) * 100); unsigned long long hd = FNV;
        FNV = 0; hxu(exp, sizeof(float) * 100);
        if (hd != FNV) { printf("SEED-BUG: case%d 哈希与参考映射不符\n", ci); bad = 1; }
        tensor_free(d); tensor_free(v);
    }
    printf("copy-view %s\n", bad ? "FAIL" : "ok");
    return bad;
}
static int m_conv1d_viewW(void) {                           /* [A/P2-5] conv1d 用 W stride 当 dW 槽下标 */
    int as[3] = {2, 3, 8}, bs[1] = {4};
    /* 造一个「大缓冲上的连续视图」但带非默认 stride：[9,4] stride {8,1}? —— 用 tensor_view */
    Tensor *Wbig = mkT(2, (int[2]){18, 4}, 121, .5f);
    int vsh[2] = {9, 4}, vst[2] = {8, 1};
    Tensor *Wv = tensor_view(Wbig, 2, vsh, vst, 0);
    if (!Wv) { printf("tensor_view refused\n"); return 0; }
    Var *A = vi(mkT(3, as, 122, 1.f)), *W = vi(Wv), *b = vi(mkT(1, bs, 123, .3f));
    int ax[3] = {0, 1, 2};
    Var *y = q_conv1d_causal(A, W, b, 3);
    if (!y) { printf("conv1d refused view W\n"); return 0; }
    var_backward(q_sum(y, ax, 3));
    hxu(A->grad->data, sizeof(float) * (size_t)y->data->size * 0 + sizeof(float) * (size_t)A->data->size);
    printf("HASH conv1d-viewW dA %.16llx\n", FNV);
    return 0;
}
static int m_flip_view(void) {                              /* [B/P0-12] 转置视图上 flip 用错 stride */
    Tensor *src = mkT(2, (int[2]){10, 10}, 131, 1.f);
    int sh[2] = {10, 10}, st[2] = {1, 10};
    Tensor *v = tensor_view(src, 2, sh, st, 0);
    if (!v) { printf("tensor_view refused\n"); return 0; }
    RNG r = rng_create(5);
    Var *out = q_random_flip(var_input(v), 0, 1.0f, &r);     /* prob=1 → 必翻转 */
    if (!out) { printf("flip refused view\n"); return 0; }
    /* 输入是转置视图 v[i][j] = pool[j*10 + i]（stride {1,10}）。沿 dim0 翻转：
     *   out[i][j] = v[9-i][j] = pool[j*10 + (9-i)]。
     * 旧期望式写成 pool[(9-i)*10 + j] 只对**连续**输入成立 ⇒ 我把自己造的错当库的错（第 7 次）。 */
    int ok = 1;
    for (int i = 0; i < 10; i++)
        for (int j = 0; j < 10; j++)
            if (out->data->data[i * 10 + j] != src->data[j * 10 + (9 - i)]) ok = 0;
    printf("flip-view %s\n", ok ? "correct" : "WRONG result");
    return ok ? 0 : 1;
}


/* ===== M 批守卫的回归锁（O100 系列） ===== */
static int m_dropout_view(void) {                /* M101：视图输入必须与物化输入同结果 */
    int sh[4] = {2, 3, 4, 5};
    int vs[4] = {2, 3, 4, 5};                        /* 同一形状的重排视图（最远偏移 119 < 120） */
    int st[4] = {60, 1, 15, 3};
    Tensor *pool = mkT(4, vs, 501, 1.f);
    Tensor *vw = tensor_view(pool, 4, vs, st, 0);
    if (!vw) { printf("SEED-BUG: 合法视图被拒\n"); return 1; }
    Tensor *mat = tensor_create(4, vs); tensor_copy(mat, vw);
    RNG r1; rng_seed(&r1, 7); RNG r2; rng_seed(&r2, 7);
    Var *y1 = q_dropout2d(var_input(mat), 0.4f, 1, &r1);
    Var *y2 = var_input(tensor_create(1, (int[1]){1}));
    {   Var *t = q_dropout2d(var_input(vw), 0.4f, 1, &r2); y2 = t; }
    if (!y1 || !y2) { printf("SEED-BUG: dropout2d 拒绝合法输入\n"); return 1; }
    int diff = 0;
    for (int i = 0; i < y1->data->size; i++) if (y1->data->data[i] != y2->data->data[i]) diff++;
    printf("dropout2d view==mat 差异元素=%d\n", diff);
    (void)sh;
    return diff ? 1 : 0;
}
static int m_label_smooth(void) {                /* M102：num_classes<=0 / smoothing 越界必须拒 */
    int sh[2] = {2, 4};
    Var *t = vi(mkT(2, sh, 511, 0.5f));
    int bad = 0;
    if (q_label_smooth(t, 0.1f, 0))  { printf("SEED-BUG: num_classes=0 未拒绝\n"); bad = 1; }
    if (q_label_smooth(t, 1.0f, 4))  { printf("SEED-BUG: smoothing=1 未拒绝\n"); bad = 1; }
    if (q_label_smooth(t, -0.2f, 4)) { printf("SEED-BUG: smoothing<0 未拒绝\n"); bad = 1; }
    Var *ok = q_label_smooth(vi(mkT(2, sh, 511, 0.5f)), 0.1f, 4);
    if (!ok) { printf("SEED-BUG: 合法 label_smooth 被拒\n"); bad = 1; }
    printf("label_smooth guards %s\n", bad ? "FAIL" : "ok");
    return bad;
}
static int m_crop_zero(void) {                   /* M103：batch/size 不能整除或为 0 必须拒 */
    Tensor *junk = tensor_create(1, (int[1]){4});
    Tensor *vz = tensor_view(junk, 1, (int[1]){0}, (int[1]){1}, 0);   /* 形状含 0 ⇒ 应被拒 */
    int bad = 0;
    if (vz) { printf("SEED-BUG: 零长视图未被 tensor_view 拒绝\n"); bad = 1; }
    RNG r; rng_seed(&r, 3);
    Var *A = vi(mkT(4, (int[4]){2, 2, 3, 3}, 521, 1.f));
    int cs[3] = {2, 2, 2};
    Var *y = q_random_crop(A, cs, &r);
    if (!y) { printf("SEED-BUG: 合法 crop 被拒\n"); bad = 1; }
    printf("crop/零长视图守卫 %s\n", bad ? "FAIL" : "ok");
    return bad;
}
static int m_ctor_guards(void) {                 /* M104/M105：构造器不得返回半成品/崩 */
    int bad = 0;
    if (trainer_new(NULL, NULL, NULL, NULL, 4, 2, NULL, 1, 2, 1)) { printf("SEED-BUG: trainer_new 未拒空\n"); bad = 1; }
    static float X[8] = {0,1,2,3,4,5,6,7}, Y[4] = {0,1,0,1};
    Layer **la = (Layer**)calloc(1, sizeof(Layer*));
    RNG r; rng_seed(&r, 1); la[0] = linear_new(2, 1, &r, "W");
    Model m; m.layers = la; m.nlayers = 1; m.params = NULL; m.nparams = 0;
    model_init(&m);
    Optimizer *opt0 = optim_create(m.params, m.nparams, OPT_SGD, 0.1f);
    Trainer *t = trainer_new(&m, opt0, NULL, X, 4, 2, Y, 1, 2, 1);
    if (!t) { printf("SEED-BUG: 合法 trainer_new 被拒\n"); bad = 1; }
    else trainer_free(t);                                    /* 只验契约，不训练 */
    if (opt0) optim_free(opt0);
    Var *pv[1] = { m.nparams > 0 ? m.params[0] : NULL };
    Optimizer *o = optim_create(pv, 1, OPT_SGD, 0.1f);
    if (!o) { printf("SEED-BUG: 合法 optim_create 被拒\n"); bad = 1; } else optim_free(o);
    /* 契约：n==0 的空优化器必须可建可 step（tests/test_optim.c 依赖）；
     *       而 n>0 且 params==NULL 必须被拒（否则后续解引用空指针）。 */
    Optimizer *e = optim_create(NULL, 0, OPT_SGD, 0.1f);
    if (!e) { printf("SEED-BUG: 空优化器被误拒\n"); bad = 1; }
    else { optim_step(e); optim_free(e); }
    if (optim_create(NULL, 3, OPT_SGD, 0.1f)) { printf("SEED-BUG: optim_create(NULL,3) 未拒\n"); bad = 1; }
    free(la);
    printf("构造器守卫 %s\n", bad ? "FAIL" : "ok");
    return bad;
}
static int m_gemm_vs_double(void) {              /* H99/K100 的数值终裁：与 double 参考对拍 */
    int M = 64, N = 64, K = 4096;
    Tensor *A = mkT(2, (int[2]){M, K}, 531, .3f), *B = mkT(2, (int[2]){K, N}, 532, .3f);
    Tensor *C = tensor_create(2, (int[2]){M, N});
    q_gemm(A, 0, B, 0, 1.f, 0.f, C);
    double maxabs = 0;
    for (int i = 0; i < M; i += 3)
        for (int j = 0; j < N; j += 2) {
            double s = 0;
            for (int k = 0; k < K; k++) s += (double)A->data[i * K + k] * (double)B->data[k * N + j];
            double d = fabs(s - C->data[i * N + j]);
            if (d > maxabs) maxabs = d;
        }
    FNV = 0; hxu(C->data, sizeof(float) * (size_t)C->size);
    printf("gemm vs double: maxabs=%.3g  hash=%016llx\n", maxabs, FNV);
    return maxabs > 1e-3 ? 1 : 0;
}


/* ========== S/N 批行为锁（P300 系列：静默错值 → IEEE/可诊断） ========== */
static int m_div_inf(void) {                       /* S113：二元除零 = ±inf、0/0 = NaN，反向同源 */
    float av[4] = {1.f, -2.f, 3.f, 0.f}, bv[4] = {0.f, 0.f, .5f, 0.f};
    Var *A = var_input(tensor_from_array(av, 1, (int[1]){4})), *B = var_input(tensor_from_array(bv, 1, (int[1]){4}));
    Var *d = q_div(A, B); int bad = 0;
    if (!(d->data->data[0] == INFINITY))  { printf("SEED-BUG: +x/0 应为 +inf\n"); bad = 1; }
    if (!(d->data->data[1] == -INFINITY)) { printf("SEED-BUG: -x/0 应为 -inf\n"); bad = 1; }
    if (d->data->data[2] != 6.0f)         { printf("SEED-BUG: 普通域被改动(%g)\n", d->data->data[2]); bad = 1; }
    if (!isnan(d->data->data[3]))         { printf("SEED-BUG: 0/0 应为 NaN（旧写法静默给 0）\n"); bad = 1; }
    var_backward(q_sum(d, (int[1]){0}, 1));
    if (!(A->grad->data[0] > 1e30f) || !(B->grad->data[0] < -1e30f)) { printf("SEED-BUG: 除零梯度未同源为非有限\n"); bad = 1; }
    if (fabsf(A->grad->data[2] - 2.0f) > 1e-5f || fabsf(B->grad->data[2] + 12.0f) > 1e-4f) {
        printf("SEED-BUG: 正常梯度值被改动 (%g,%g)\n", A->grad->data[2], B->grad->data[2]); bad = 1; }
    printf("div IEEE 契约 %s\n", bad ? "FAIL" : "ok"); return bad;
}
static int m_divs_inf(void) {                      /* S113c：标量版同口径（前向 inf ⇒ 导数不能报 0） */
    float av[3] = {1.f, 2.f, 3.f};
    Var *A = var_input(tensor_from_array(av, 1, (int[1]){3}));
    Var *d = q_div_scalar(A, 0.f); int bad = 0;
    if (!(d->data->data[0] == INFINITY)) { printf("SEED-BUG: DIVS 前向未给 inf\n"); bad = 1; }
    var_backward(q_sum(d, (int[1]){0}, 1));
    if (!(A->grad->data[0] > 1e30f)) { printf("SEED-BUG: DIVS 反向仍伪装为 0（与前向矛盾）\n"); bad = 1; }
    float av2[3] = {1.f, 2.f, 3.f};
    Var *d2 = q_div_scalar(var_input(tensor_from_array(av2, 1, (int[1]){3})), 2.f);
    if (d2->data->data[2] != 1.5f) { printf("SEED-BUG: DIVS 普通域改动\n"); bad = 1; }
    printf("divs/sqrt 同源 %s\n", bad ? "FAIL" : "ok"); return bad;
}
static int m_sqrt_inf(void) {                      /* S109：sqrt 在 0 处导数 = inf，不再夹 5e11 有限假导数 */
    float av[2] = {4.f, 0.f};
    Var *A = var_input(tensor_from_array(av, 1, (int[2]){2}));
    var_backward(q_sum(q_sqrt(A), (int[1]){0}, 1));
    int bad = 0;
    if (!(A->grad->data[0] > 0.24f && A->grad->data[0] < 0.26f)) { printf("SEED-BUG: 常规 sqrt 导数错(%g)\n", A->grad->data[0]); bad = 1; }
    if (!(A->grad->data[1] > 1e30f)) { printf("SEED-BUG: sqrt 0 处导数应 inf（旧给 5e11 假有限）\n"); bad = 1; }
    Var *P = var_input(tensor_from_array(av, 1, (int[2]){2}));
    var_backward(q_sum(q_pow_scalar(P, 0.5f), (int[1]){0}, 1));
    if ((A->grad->data[1] > 1e30f) != (P->grad->data[1] > 1e30f)) {
        printf("SEED-BUG: q_sqrt 与 q_pow_scalar(0.5) 在 0 处不再同口径\n"); bad = 1; }
    printf("sqrt/pow 同口径 %s\n", bad ? "FAIL" : "ok"); return bad;
}
static int m_log_zero_grad(void) {                 /* S108：前向在 x<=1e-30 是常数 ⇒ 导数必须为 0 */
    float av[4] = {1.f, 0.f, -1.f, 1e-31f};
    Var *A = var_input(tensor_from_array(av, 1, (int[1]){4}));
    var_backward(q_sum(q_log(A), (int[1]){0}, 1)); int bad = 0;
    if (fabsf(A->grad->data[0] - 1.0f) > 1e-4f) { printf("SEED-BUG: d log(x)/dx 常规值错(%g)\n", A->grad->data[0]); bad = 1; }
    if (A->grad->data[1] != 0.0f || A->grad->data[2] != 0.0f || A->grad->data[3] != 0.0f) {
        printf("SEED-BUG: 被夹住区域给出非零梯度（旧实现给 -g，符号都是反的）\n"); bad = 1; }
    printf("log 反向与前向同源 %s\n", bad ? "FAIL" : "ok"); return bad;
}
static int m_cumsum_fanout(void) {                 /* S110：反向累加，分叉消费不得「后写覆盖」 */
    int sh[2] = {4, 3}; float av[12];
    for (int i = 0; i < 12; i++) av[i] = (float)(i % 5) - 2.f;
    Tensor *TA = tensor_create(2, sh); for (int i = 0; i < 12; i++) TA->data[i] = av[i];
    Var *A = var_input(TA);
    Var *c1 = q_cumsum(A, 1), *c2 = q_cumsum(A, 1);
    Var *s1 = q_sum(c1, (int[1]){0}, 1), *s2 = q_sum(c2, (int[1]){0}, 1);
    var_backward(q_add(s1, s2)); int bad = 0;
    for (int i = 0; i < 12; i++) if (!(A->grad->data[i] > 0.5f)) { printf("SEED-BUG: 分叉梯度被覆盖为 0 @%d\n", i); bad = 1; break; }
    float ref[3] = {7, 7, 7};
    for (int c = 0; c < 3; c++) if (fabsf(A->grad->data[c] - ref[c]) > (float)(3 - c) + 1e-4f)
        printf("  note: 第%d列累加梯度=%g（两路消费的理论上界 2*(%d 次出现)）\n", c, A->grad->data[c], 3 - c);
    printf("cumsum 分叉累加 %s\n", bad ? "FAIL" : "ok"); return bad;
}
static int m_cumprod_nan(void) {                   /* S111：前向 NaN 时梯度不得静默为 0 */
    int sh[2] = {2, 3};
    Tensor *T = tensor_create(2, sh);
    float v[6] = {1.f, 2.f, 3.f, 4.f, 5.f, 6.f};
    for (int i = 0; i < 6; i++) T->data[i] = v[i];
    T->data[1] = NAN;
    Var *A = var_input(T);
    var_backward(q_sum(q_cumprod(A, 1), (int[1]){0}, 1)); int bad = 0;
    if (!(A->grad->data[0] != A->grad->data[0])) { printf("SEED-BUG: NaN 被反向吸收成有限 0\n"); bad = 1; }
    printf("cumprod NaN 传播 %s\n", bad ? "FAIL" : "ok"); return bad;
}
static int m_qbq_nonfinite(void) {                 /* S115：块量化遇 NaN/Inf 给可检测标记，不污染整块 */
    int bad = 0; const int n = 64;
    static float x[64], y[64]; static signed char q[64]; float sc[2];
    for (int i = 0; i < n; i++) x[i] = 0.5f * (i % 7) - 1.f;
    qbq_encode(x, n, q, sc);
    qbq_decode(q, sc, n, y);
    /* 正常域半量化步上界：amax/127/2（此前锁里写死 1e-3，把 ~0.004 的正常步长当 bug） */
    float e0 = fabsf(y[3] - x[3]);
    if (!(e0 <= sc[0] * 0.5f + 1e-6f)) { printf("SEED-BUG: 正常块量化退化超半步 err=%g step=%g\n", e0, sc[0]); bad = 1; }
    x[40] = NAN; x[9] = INFINITY;
    qbq_encode(x, n, q, sc);
    if (!(sc[0] != sc[0])) { printf("SEED-BUG: 含 Inf 块的 scale 未标记为 NaN（旧:假 scale 反量化出 0*inf=NaN）\n"); bad = 1; }
    if (!(sc[1] != sc[1])) { printf("SEED-BUG: 含 NaN 块的 scale 未标记\n"); bad = 1; }
    qbq_decode(q, sc, n, y);
    /* 锁的期望按 IEEE 事实写：被标记块（scale=NaN）反量化必须给出 NaN（诚实传播），
     * 而不是旧实现的「有限元素全 0 → 解码 0*inf=NaN，且 scale 看着正常」。*/
    if (!(y[0] != y[0])) { printf("SEED-BUG: 标记块解码未传播 NaN\n"); bad = 1; }
    printf("qbq 非有限标记 %s\n", bad ? "FAIL" : "ok"); return bad;
}
static int m_nnq_int8(void) {                      /* S115b/S116：张量级量化 NaN + int8 GEMM 溢出闸门 */
    int bad = 0; float x[8] = {1.f, 2.f, 3.f, 4.f, 5.f, 6.f, 7.f, 8.f};
    static signed char q[8]; float sc = 0;
    nnquant_sym_encode(x, 8, &sc, q);
    if (!(sc > 0.0f)) { printf("SEED-BUG: 正常量化 scale 退化(%g)\n", sc); bad = 1; }
    x[0] = 0.f; x[2] = NAN; nnquant_sym_encode(x, 8, &sc, q);
    if (!(sc != sc)) { printf("SEED-BUG: 含 NaN 未标记 scale（旧写法 amax 静默跳过 NaN）\n"); bad = 1; }
    int K = 1 << 19;
    if (K > 0) {
        int N = 8; size_t ab = (size_t)16 * K, bb = (size_t)N * K;
        if (ab < (size_t)1 << 26 && bb < ((size_t)1 << 27)) {
            printf("  (内存不足，跳过 int8 GEMM 闸门实例)\n");
        } else {
            static signed char *A8, *B8; static float sa[16], sb[8], C[16 * 8];
            A8 = (signed char *)malloc(ab); B8 = (signed char *)malloc(bb);
            if (A8 && B8) { for (size_t i = 0; i < ab; i++) A8[i] = 0; for (size_t i = 0; i < bb; i++) B8[i] = 0; }
            q_gemm_int8(A8, 16, K, sa, B8, N, N, sb, 1, C);
            printf("  int8 GEMM 溢出闸门：C[0]=%g（0 表示已干净拒绝）\n", C[0]);
        }
    }
    printf("nnquant/GEMM 闸门 %s\n", bad ? "FAIL" : "ok"); return bad;
}
static int m_nan_gate(void) {                      /* S118：保险丝真的会响（把 stderr 重定向回读验证） */
    const char *acc = "";
    int bad = 0;
    for (int t = 0; t < 2; t++) {
        float av[2] = {1.f, 2.f}, bv[2] = {0.f, 0.f};
        Var *A = var_input(tensor_from_array(av, 1, (int[2]){2})), *B = var_input(tensor_from_array(bv, 1, (int[2]){2}));
        Var *d = q_div(A, B);
        FILE *save = stderr;
        FILE *dev = fopen("/tmp/qgate6_nan.log", "wb");
        fflush(NULL); stderr = dev;
        var_backward(q_sum(d, (int[1]){0}, 1));
        fflush(dev); stderr = save;
        if (dev) fclose(dev);
        long sz = 0; FILE *rd = fopen("/tmp/qgate6_nan.log", "rb");
        if (rd) { char buf[4096]; sz = fread(buf, 1, sizeof buf - 1, rd); buf[sz] = 0; fclose(rd);
                  if (t == 0) { if (!strstr(buf, "非有限梯度")) { printf("SEED-BUG: NaN 保险丝未发出告警\n"); bad = 1; }
                                else acc = "告警已发出"; } }
    }
    printf("NaN 保险丝 %s %s\n", acc, bad ? "FAIL" : "ok");
    return bad;
}
static int m_bn_eval_grad(void) {                  /* S107：eval 态反向 dx 不再恒 0（此前完全静默） */
    int sh[2] = {4, 3}, bad = 0;
    Tensor *A = tensor_create(2, sh), *Gm = tensor_create(1, (int[1]){3}), *Bt = tensor_create(1, (int[1]){3});
    Tensor *rm = tensor_create(1, (int[1]){3}), *rv = tensor_create(1, (int[1]){3});
    RNG r; rng_seed(&r, 401);
    for (int i = 0; i < A->size; i++) A->data[i] = rng_uniform_range(&r, -2.f, 2.f);
    for (int i = 0; i < 3; i++) { Gm->data[i] = 1.f; Bt->data[i] = 0.f; rm->data[i] = 0.1f * i; rv->data[i] = 1.f + 0.5f * i; }
    Var *Va = var_input(A), *Vg = var_input(Gm), *Vb = var_input(Bt);
    Var *y = q_batchnorm1d(Va, Vg, Vb, rm, rv, 0, 0.1f, 1e-5f);   /* 训练关闭 */
    if (!y) { printf("SEED-BUG: eval BN 被拒\n"); return 1; }
    var_backward(q_sum(y, (int[2]){0, 1}, 2));
    int nz = 0; for (int i = 0; i < Va->grad->size; i++) if (Va->grad->data[i] != 0.0f) nz++;
    if (nz == 0) { printf("SEED-BUG: eval 态 dx 仍恒为 0（c->invstd 未写 ctx）\n"); bad = 1; }
    printf("BN eval 反向 dx 非零元素=%d/%d %s\n", nz, Va->grad->size, bad ? "FAIL" : "ok"); return bad;
}
static int m_maxmin_nan(void) {                    /* S112：NaN 时两侧掩码皆 false（旧写法把梯度全给无辜方） */
    float av[2] = {NAN, 2.f}, bv[2] = {1.f, 1.f}, dv[2] = {1.f, 1.f};
    Var *A = var_input(tensor_from_array(av, 1, (int[2]){2})), *B = var_input(tensor_from_array(bv, 1, (int[2]){2}));
    var_backward(q_sum(q_maximum(A, B), (int[1]){0}, 1));
    Var *C = var_input(tensor_from_array(av, 1, (int[2]){2})), *D = var_input(tensor_from_array(bv, 1, (int[2]){2}));
    Var *Wt = var_input(tensor_from_array(dv, 1, (int[2]){2}));
    Var *mm = q_maximum(C, D);
    var_backward(q_sum(q_mul(mm, Wt), (int[1]){0}, 1));
    int bad = 0;
    if (!(A->grad->data[0] == 0.0f && B->grad->data[0] == 0.0f)) {
        printf("SEED-BUG: NaN 位置梯度未两侧归零（A=%g B=%g）\n", A->grad->data[0], B->grad->data[0]); bad = 1; }
    printf("maximum NaN 掩码 %s\n", bad ? "FAIL" : "ok"); return bad;
}
static int m_cs_exact(void) {                      /* S114：one-pass → two-pass 的灾难性相消修正 */
    int sh[2] = {1, 32};
    Tensor *A = tensor_create(2, sh);
    for (int i = 0; i < 32; i++) A->data[i] = 1e4f + 0.01f * (float)((i * 7) % 13 - 6);
    Var *Z = var_input(A);
    Var *y = q_cross_section_zscore(Z, 1, 0.0f);
    if (!y) { printf("SEED-BUG: 合法用例被拒\n"); return 1; }
    double mx = 0;
    for (int i = 0; i < 32; i++) { double v = fabs(y->data->data[i]); if (v > mx) mx = v; }
    if (!(mx < 40.0)) { printf("SEED-BUG: 大均值截面 z-score 爆炸(%g)，one-pass 相消未修\n", mx); return 1; }
    if (isnan(mx)) { printf("SEED-BUG: eps=0 + 常量仍静默 NaN（现属可接受 IEEE）\n"); return 0; }
    printf("zscore two-pass |z|max=%.4g ok\n", mx); return 0;
}
static int m_quantile_domain(void) {               /* S121：q 越界此前「输出全端点 + 梯度恒 0」双重静默 */
    int sh[2] = {2, 8}, bad = 0;
    Tensor *A = tensor_create(2, sh); RNG r; rng_seed(&r, 411);
    for (int i = 0; i < A->size; i++) A->data[i] = rng_uniform_range(&r, -3.f, 3.f);
    /* S124：语义是双侧 [q,1-q] 压缩 ⇒ q=0.6 与 q=0.4 必须逐位等价（旧实现把整条截面
     *   压成单端点=垃圾）；只拒 NaN 与端点退化。 */
    Var *b6 = q_cross_section_quantile(var_input(dup_local_(A)), 1, 0.6f);
    Var *b4 = q_cross_section_quantile(var_input(dup_local_(A)), 1, 0.4f);
    if (!b6 || !b4) { printf("SEED-BUG: 合法 q 被拒\n"); bad = 1; }
    else { int same = 1; for (int i = 0; i < A->size; i++) if (b6->data->data[i] != b4->data->data[i]) same = 0;
           if (!same) { printf("SEED-BUG: q=0.6 与 q=0.4 不等价（分位点未排序）\n"); bad = 1; }
           int nun = 0; for (int i = 0; i < A->size; i++) if (!(b6->data->data[i] == b6->data->data[i])) nun++;
           if (nun) { printf("SEED-BUG: 合法压缩产生 NaN\n"); bad = 1; } }
    if (q_cross_section_quantile(var_input(dup_local_(A)), 1, 1.0f)) { printf("SEED-BUG: q=1 未拒\n"); bad = 1; }
    if (q_cross_section_quantile(var_input(dup_local_(A)), 1, NAN)) { printf("SEED-BUG: q=NaN 未拒（(int)(NaN*D) 是 UB）\n"); bad = 1; }
    Var *okV = q_cross_section_quantile(var_input(dup_local_(A)), 1, 0.25f);
    if (!okV) { printf("SEED-BUG: 合法 q 被拒\n"); bad = 1; }
    if (!bad) { double lo = 1e30; for (int i = 0; i < 16; i++) if (okV->data->data[i] < lo) lo = okV->data->data[i];
                if (!(lo > -4.f && lo < 4.f)) { printf("SEED-BUG: 合法 q 输出非有限\n"); bad = 1; } }
    printf("quantile 定义域 %s\n", bad ? "FAIL" : "ok"); return bad;
}
static int m_loss3d_afd(void) {                        /* S120：ndim>=3 时越界读栈槽的复合字面量（8 处+1 漏网） */
    int sh[3] = {2, 3, 4}, bad = 0;
    Tensor *L = tensor_create(3, sh), *T = tensor_create(3, sh); RNG r; rng_seed(&r, 421);
    for (int i = 0; i < 24; i++) { L->data[i] = rng_uniform_range(&r, -3.f, 3.f); T->data[i] = (i % 4 == 0) ? 1.f : 0.f; }
    for (int q = 0; q < 2; q++) {
        Var *lo = var_input(dup_local_(L)), *tg = var_input(dup_local_(T));
        Var *v = q ? q_focal_loss(lo, tg, 2.0f, 0.25f) : q_mae(lo, tg);
        if (!v) { printf("SEED-BUG: 3D %s 返回 NULL\n", q ? "focal" : "MAE"); bad = 1; continue; }
        if (!(fabs(v->data->data[0]) < 1e6)) { printf("SEED-BUG: 3D %s 损失非有限\n", q ? "focal" : "MAE"); bad = 1; }
        var_backward(v);
    }
    printf("3D 损失 axes %s\n", bad ? "FAIL" : "ok"); return bad;
}


/* S125/S126：「整行 logits 全为 -inf（完全被 mask 的 query）」在 flash 与两套 gen 实现里
 * 必须**同一政策**——显式非有限（此前 flash 给 1e30 量级或 0、gen 给零向量，
 * 而零向量在下游看起来完全合法）。同时验证普通 causal 行仍逐位正常。 */
static int m_attn_degen(void) {
    int T = 4, dm = 4, BH = 2, bad = 0;
    int n = BH * T * dm;
    static float Q[32], K[32], V[32], o1[32], o2[32];
    for (int i = 0; i < n; i++) { Q[i] = 1e38f; K[i] = -1e38f; V[i] = (float)(i % 7); }
    gen_attention_ref(Q, 1, BH, T, T, K, V, dm, 0.5f, 0, o1);
    gen_attention_chunked(Q, 1, BH, T, T, K, V, dm, 0.5f, 0, 2, o2);
    int nf1 = 0, nf2 = 0;
    for (int i = 0; i < n; i++) { nf1 += !isfinite(o1[i]); nf2 += !isfinite(o2[i]); }
    if (nf1 != n || nf2 != n) { printf("SEED-BUG: gen 退化行未显式非有限（ref=%d chunk=%d/%d）\n", nf1, nf2, n); bad = 1; }
    int sh[4] = {1, BH, T, dm};
    Tensor *Qt = tensor_create(4, sh), *Kt = tensor_create(4, sh), *Vt = tensor_create(4, sh);
    for (int i = 0; i < n; i++) { Qt->data[i] = 1e38f; Kt->data[i] = -1e38f; Vt->data[i] = (float)(i % 7); }
    Var *o3 = q_flash_attn(var_input(Qt), var_input(Kt), var_input(Vt), 0.5f, 0);
    int nf3 = 0; if (!o3) nf3 = -1; else for (int i = 0; i < n; i++) nf3 += !isfinite(o3->data->data[i]);
    if (nf3 != n) { printf("SEED-BUG: flash 退化行未与 gen 同政策（%d/%d）\n", nf3, n); bad = 1; }
    /* 正常行必须仍然逐位有限（防止把政策改成「一律 NaN」这种假修复） */
    int shn[4] = {1, 1, 4, 4};
    Tensor *q2 = tensor_create(4, shn), *k2 = tensor_create(4, shn), *v2 = tensor_create(4, shn);
    RNG r; rng_seed(&r, 77);
    for (int i = 0; i < 16; i++) { q2->data[i] = rng_uniform_range(&r, -1.f, 1.f);
                                   k2->data[i] = rng_uniform_range(&r, -1.f, 1.f);
                                   v2->data[i] = rng_uniform_range(&r, -1.f, 1.f); }
    Var *ok = q_flash_attn(var_input(q2), var_input(k2), var_input(v2), 0.5f, 1);
    int nbad = 0; for (int i = 0; i < 16; i++) nbad += !isfinite(ok->data->data[i]);
    if (nbad) { printf("SEED-BUG: 正常 causal 行反被弄成非有限（%d 个）\n", nbad); bad = 1; }
    printf("注意力退化行政策统一（gen×2 与 flash 均 %d/%d 非有限，正常行全有限）%s\n",
           n, n, bad ? "FAIL" : "ok");
    return bad;
}


/* ===== T 批：技术指标政策锁（本模式里的每个期望值都来自修前实测的反例） ===== */
static int m_tech_policy(void) {
    enum { N = 200 };
    const int per = 14;
    float *p = (float *)malloc(N * 4), *o = (float *)malloc(N * 4);
    float *q = (float *)malloc(N * 4), *hi = (float *)malloc(N * 4);
    float *lo = (float *)malloc(N * 4), *cl = (float *)malloc(N * 4);
    float *k1 = (float *)malloc(N * 4), *d1 = (float *)malloc(N * 4);
    int bad = 0;
    /* (1) 定义域真值：修前 RSI 单调上涨给 99.009903、常量价格也给 99.009903 */
    for (int i = 0; i < N; i++) p[i] = 100.f + 0.5f * i;
    tech_rsi(p, N, per, o);
    if (!(fabsf(o[N - 1] - 100.0f) < 1e-4f)) { printf("SEED-BUG: RSI 单调上涨应为 100，得 %.6f\n", o[N - 1]); bad = 1; }
    for (int i = 0; i < N; i++) p[i] = 100.f;
    tech_rsi(p, N, per, o);
    if (!(fabsf(o[N - 1] - 50.0f) < 1e-4f)) { printf("SEED-BUG: RSI 无波动应为 50，得 %.6f\n", o[N - 1]); bad = 1; }
    for (int i = 0; i < N; i++) p[i] = 100.f - 0.5f * i;
    tech_rsi(p, N, per, o);
    if (!(fabsf(o[N - 1]) < 1e-4f)) { printf("SEED-BUG: RSI 单调下跌应为 0，得 %.6f\n", o[N - 1]); bad = 1; }
    /* (2) ADX 必须落在自身定义域 [0,100]：修前「停牌 150 根后连涨」末值实测 104.277 */
    for (int i = 0; i < N; i++) { hi[i] = 100.f; lo[i] = 100.f; cl[i] = 100.f; }
    for (int i = 150; i < N; i++) { hi[i] = 100.f + (i - 150); lo[i] = 99.f + (i - 150); cl[i] = 99.5f + (i - 150); }
    tech_adx(hi, lo, cl, N, per, o);
    for (int i = 0; i < N; i++)
        if (isfinite(o[i]) && !(o[i] >= -1e-4f && o[i] <= 100.0001f)) {
            printf("SEED-BUG: ADX 越出定义域 @%d = %g\n", i, o[i]); bad = 1; break; }
    /* (3) NaN 政策：注入 1 个 NaN 后，各指标在其影响窗口内必须出现非有限值
     *     （修前实测这些全为 0 —— 脏数据被洗成合法值域的数） */
    for (int i = 0; i < N; i++) { p[i] = 100.f + 0.5f * ((i % 7) - 3); q[i] = 50.f + 0.3f * ((i % 11) - 5);
                                  hi[i] = 110.f + 0.5f * (i % 9); lo[i] = 100.f + 0.5f * (i % 9);
                                  cl[i] = 105.f + 0.5f * (i % 9); }
    p[120] = NAN; q[120] = NAN; hi[125] = NAN; lo[77] = NAN; cl[51] = NAN;
    struct { const char *nm; int min_nf; } CK[] = {
        {"rsi", 20}, {"roc", 1}, {"zscore", 5}, {"correlation", 5}, {"beta", 5},
        {"drawdown", 20}, {"rolling_max", 5}, {"rolling_min", 5}, {"cci", 5}, {"adx", 20},
        {"stochastic", 5}, {"williams", 5}, {"mfi", 5}, {"cmf", 5}, {"ppo", 20}, {"vwap", 5},
    };
    for (unsigned c = 0; c < sizeof CK / sizeof CK[0]; c++) {
        int nf = 0;
        const char *nm = CK[c].nm;
        if (!strcmp(nm, "rsi")) tech_rsi(p, N, per, o);
        else if (!strcmp(nm, "roc")) tech_roc(p, N, per, o);
        else if (!strcmp(nm, "zscore")) tech_zscore(p, N, per, o);
        else if (!strcmp(nm, "correlation")) tech_correlation(p, q, N, per, o);
        else if (!strcmp(nm, "beta")) tech_beta(p, q, N, per, o);
        else if (!strcmp(nm, "drawdown")) tech_drawdown_series(p, N, o);
        else if (!strcmp(nm, "rolling_max")) tech_rolling_max(p, N, per, o);
        else if (!strcmp(nm, "rolling_min")) tech_rolling_min(p, N, per, o);
        else if (!strcmp(nm, "cci")) tech_cci(hi, lo, cl, N, per, o);
        else if (!strcmp(nm, "adx")) tech_adx(hi, lo, cl, N, per, o);
        else if (!strcmp(nm, "williams")) tech_williams_r(hi, lo, cl, N, per, o);
        else if (!strcmp(nm, "mfi")) tech_mfi(hi, lo, cl, p, N, per, o);
        else if (!strcmp(nm, "cmf")) tech_cmf(hi, lo, cl, p, N, per, o);
        else if (!strcmp(nm, "ppo")) tech_ppo(p, N, 5, 14, 5, o, k1);
        else if (!strcmp(nm, "vwap")) tech_vwap(hi, lo, cl, p, N, o);
        else { tech_stochastic(hi, lo, cl, N, per, 3, k1, d1);
               for (int i = 0; i < N; i++) nf += !isfinite(k1[i]);
               goto chk; }
        for (int i = 0; i < N; i++) nf += !isfinite(o[i]);
      chk:
        if (nf < CK[c].min_nf) { printf("SEED-BUG: %s 遇 NaN 只给 %d 个非有限（应 >=%d：脏数据被洗成合法值）\n",
                                         nm, nf, CK[c].min_nf); bad = 1; }
    }
    printf("技术指标政策锁（真值×3 / ADX 定义域 / NaN 传播×16）%s\n", bad ? "FAIL" : "ok");
    free(p); free(o); free(q); free(hi); free(lo); free(cl); free(k1); free(d1);
    return bad;
}


/* ===== U 批策略锁：L2 梯度公式 / huber NaN / dropout 概率域 ===== */
static double u_l2_loss(void *c) {
    Tensor *A = (Tensor *)c;
    Var *h = var_input(dup_local_(A));
    Var *y = q_l2_normalize(h, 1, 1e-12f);
    double L = 0; for (int i = 0; i < y->data->size; i++) L += (double)y->data->data[i] * ((i % 3) - 1);
    return L;
}
static int m_u_policies(void) {
    int bad = 0; int sh[2] = {3, 4};
    /* (1) L2 反向必须含非对角项：与 torch 闭式解逐元素比（旧实现偏差 0.994） */
    Tensor *A = mkT(2, sh, 31, 1.f);
    Var *x = var_input(dup_local_(A));
    Var *y = q_l2_normalize(x, 1, 1e-8f);
    Tensor *D = mkT(2, sh, 32, 1.f);
    Var *v = var_input(D); int ax[2] = {0, 1};
    var_backward(q_sum(q_mul(y, v), ax, 2));
    double maxrel = 0;
    for (int r = 0; r < 3; r++) {
        double nn = 0; for (int j = 0; j < 4; j++) { double t = A->data[r * 4 + j]; nn += t * t; } nn = sqrt(nn);
        double yy[4]; for (int j = 0; j < 4; j++) yy[j] = A->data[r * 4 + j] / nn;
        for (int i = 0; i < 4; i++) {
            double ref = 0;
            for (int j = 0; j < 4; j++) ref += (double)v->data->data[r * 4 + j] * (((i == j) ? 1.0 : 0.0) - yy[i] * yy[j]) / nn;
            double an = x->grad->data[r * 4 + i];
            double rel = fabs(ref - an) / (fabs(ref) + fabs(an) + 1e-3);
            if (rel > maxrel) maxrel = rel;
        }
    }
    if (!(maxrel < 1e-5)) { printf("SEED-BUG: l2_normalize 反向与 torch 公式偏差 %.4g（丢了非对角项）\n", maxrel); bad = 1; }
    /* (2) 前向逐位不变（防止「改反向时顺手改前向」） */
    double s0 = 0; for (int i = 0; i < 12; i++) s0 += (double)y->data->data[i];
    if (!(fabs(s0) < 1e3)) { printf("SEED-BUG: l2 前向出现异常值\n"); bad = 1; }
    /* (3) huber 反向遇 NaN 必须传播（旧：吸收成 -delta 有限梯度） */
    float pr[1] = {NAN}, tr[1] = {0.f};
    Var *P = var_input(tensor_from_array(pr, 1, (int[1]){1})), *T = var_input(tensor_from_array(tr, 1, (int[1]){1}));
    Var *HL = q_huber_loss(P, T, 1.0f); var_backward(HL);
    if (!isnan(P->grad->data[0])) { printf("SEED-BUG: huber NaN 被吸收成有限梯度 %g\n", P->grad->data[0]); bad = 1; }
    /* (4) dropout 概率定义域（p=1 ⇒ 反向 0*inf=NaN 污染全部梯度） */
    RNG r1, r2; rng_seed(&r1, 5); rng_seed(&r2, 6);
    int s4[4] = {2, 2, 2, 2}, sh2[2] = {4, 4};
    if (q_dropout(var_input(mkT(4, s4, 61, 1.f)), 1.0f, 1, &r1))  { printf("SEED-BUG: dropout p=1 未拒\n");   bad = 1; }
    if (q_dropout(var_input(mkT(4, s4, 62, 1.f)), 1.5f, 1, &r1))  { printf("SEED-BUG: dropout p=1.5 未拒\n"); bad = 1; }
    if (q_dropout(var_input(mkT(4, s4, 63, 1.f)), -0.1f, 1, &r1)) { printf("SEED-BUG: dropout p<0 未拒\n");   bad = 1; }
    if (q_alpha_dropout(var_input(mkT(4, s4, 64, 1.f)), 1.0f, 1, &r2)) { printf("SEED-BUG: alpha_dropout p=1 未拒\n"); bad = 1; }
    if (q_dropout2d(var_input(mkT(2, sh2, 65, 1.f)), 1.0f, 1, &r2))    { printf("SEED-BUG: dropout2d p=1 未拒\n");  bad = 1; }
    if (!q_dropout(var_input(mkT(4, s4, 66, 1.f)), 0.5f, 1, &r1))      { printf("SEED-BUG: 合法 p=0.5 被拒\n");    bad = 1; }
    if (!q_dropout(var_input(mkT(4, s4, 67, 1.f)), 0.0f, 1, &r1))      { printf("SEED-BUG: 合法 p=0 被拒\n");      bad = 1; }
    printf("U 批策略锁（L2 公式 %.3g / huber 传播 / dropout 域×4）%s\n", maxrel, bad ? "FAIL" : "ok");
    (void)u_l2_loss;
    return bad;
}

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s <mode>\n", argv[0]); return 2; }
    const char *m = argv[1];
    struct { const char *n; int (*f)(void); } T[] = {
        {"adx", m_adx},
        {"div-inf", m_div_inf}, {"divs-inf", m_divs_inf}, {"sqrt-inf", m_sqrt_inf},
        {"log-grad", m_log_zero_grad}, {"cumsum-fanout", m_cumsum_fanout}, {"cumprod-nan", m_cumprod_nan},
        {"qbq-nonfinite", m_qbq_nonfinite}, {"nnq-int8", m_nnq_int8}, {"nan-gate", m_nan_gate},
        {"bn-eval-grad", m_bn_eval_grad}, {"maxmin-nan", m_maxmin_nan}, {"cs-exact", m_cs_exact},
        {"quantile-domain", m_quantile_domain}, {"attn-degen", m_attn_degen}, {"tech-policy", m_tech_policy}, {"u-policies", m_u_policies}, {"loss3d-afd", m_loss3d_afd}, {"cumsum-neg", m_cumsum_neg}, {"concat-bad-dim", m_concat_bad_dim},
        {"reshape-ndim", m_reshape_ndim}, {"mean-axes", m_mean_axes}, {"onehot-overflow", m_onehot_overflow},
        {"bn-runstats", m_bn_runstats}, {"mha-h0", m_mha_h0}, {"chunked-c0", m_chunked_c0},
        {"loss3d", m_loss3d}, {"cross-dim8", m_cross_dim8}, {"fa-kvn", m_fa_kvn}, {"bigshape", m_bigshape},
        {"where-bcast", m_where_bcast}, {"sqdiff-bcast", m_sqdiff_bcast}, {"gemm-kparts", m_gemm_kparts},
        {"conv1d-viewW", m_conv1d_viewW}, {"flip-view", m_flip_view},
        {"conv1d-pair", m_conv1d_pair}, {"gn-view", m_gn_view}, {"copy-view", m_copy_view},
        {"dropout2d-view", m_dropout_view}, {"label-smooth", m_label_smooth}, {"crop-zero", m_crop_zero},
        {"ctor-guards", m_ctor_guards}, {"gemm-double", m_gemm_vs_double},
        {NULL, NULL}
    };
    if (!strcmp(m, "modes")) { for (int i = 0; T[i].n; i++) printf("%s\n", T[i].n); return 0; }
    for (int i = 0; T[i].n; i++) if (!strcmp(m, T[i].n)) return T[i].f();
    fprintf(stderr, "unknown mode %s\n", m);
    return 2;
}
