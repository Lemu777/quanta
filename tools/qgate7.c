/* bed7（v9 新增面验证床）：同事 v9.0 的性能重构（转置小片原语 / GEMM 打包 / binary_fwd 4 骨架 /
 * det_acc 块号化）必须满足两条不变式：
 *   (I1) 数值逐位不变          —— 与 double 参考、与 v8.3.0 语义对齐
 *   (I2) NaN/广播等语义只有一个定义点 —— 4 种广播形态不得给出两套结果
 * 用法同 bed6：一个模式一个进程，ASan 抓越界；打印 SEED-BUG 即失败。
 * 判据纪律（本床上一次踩过的坑）：void 返回的 API 被闸门拒绝时不改写输出 ——
 * 必须先判断"有没有写"，否则会把「正确拒绝」误读成「算错」（我此前就误判过两次）。 */
#include "q_tensor.h"
#include "q_autograd.h"
#include "q_ops.h"
#include "q_gemm.h"
#include "q_loss.h"
#include "q_random.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <omp.h>

static int chk_written(const float *c, int n, float fill) {
    for (int i = 0; i < n; i++) if (c[i] != fill) return 1;
    return 0;
}
static Tensor *tensor_view_from(float *base, int rows, int cols, int s0, int s1) {
    Tensor *t = (Tensor *)calloc(1, sizeof(Tensor));
    t->ndim = 2; t->shape[0] = rows; t->shape[1] = cols;
    t->stride[0] = s0; t->stride[1] = s1;
    long reach = (long)(rows - 1) * s0 + (long)(cols - 1) * s1;
    t->size = (int)(reach + 1); t->data = base; t->owns_data = 0;
    return t;
}
/* ---------- (1) 转置小片原语：语义 dst[r*dld+c] = src[c*sld+r] 的穷举对照 ---------- */
static int m_t2d(void) {
    int szs[] = {1, 2, 15, 16, 17, 31, 32, 33, 48, 64, 100};
    int slds[] = {0, 1, 2, 3, 4, 5, 8, 16};
    float *src = (float *)malloc(sizeof(float) * 20000);
    float *d1 = (float *)malloc(sizeof(float) * 20000);
    float *d2 = (float *)malloc(sizeof(float) * 20000);
    RNG r; rng_seed(&r, 3);
    for (int i = 0; i < 20000; i++) src[i] = rng_uniform_range(&r, -3.f, 3.f);
    int bad = 0, cases = 0;
    for (unsigned a = 0; a < sizeof szs / sizeof *szs; a++)
      for (unsigned b = 0; b < sizeof szs / sizeof *szs; b++)
        for (unsigned c = 0; c < sizeof slds / sizeof *slds; c++) {
            int nr = szs[a], nc = szs[b], sld = slds[c];
            long need = (long)(nc - 1) * sld + nr;              /* 源侧最远可达 */
            if (need > 20000 || need < 0) continue;
            int dld = nc + ((a + b + c) % 3);                   /* 目的行距留缝隙，覆盖非紧凑 */
            memset(d1, 0x7b, sizeof(float) * 20000);
            memset(d2, 0x7b, sizeof(float) * 20000);
            q_transpose_2d(src, sld, d1, dld, nr, nc);
            for (int rr = 0; rr < nr; rr++)
                for (int cc = 0; cc < nc; cc++) d2[(long)rr * dld + cc] = src[(long)cc * sld + rr];
            int diff = 0;
            for (long i = 0; i < (long)nr * dld; i++) if (d1[i] != d2[i]) diff++;
            cases++;
            if (diff) { printf("SEED-BUG: q_transpose_2d nr=%d nc=%d sld=%d dld=%d 差异=%d\n", nr, nc, sld, dld, diff); bad = 1; }
        }
    printf("转置原语穷举 %d 组（含 sld=0/非紧凑 dld）%s\n", cases, bad ? "FAIL" : "ok");
    free(src); free(d1); free(d2);
    return bad;
}
/* ---------- (2) GEMM 4 种转置形态 × 紧凑/非紧凑/0-stride 视图，与 double 参考比 ----------
 * 关键纪律：视图全部由「大缓冲 + tensor_view」构造，最远可达偏移在缓冲内 ——
 * 既覆盖 pack 的 stride 感知路径，又不越自己的界（上一版我在这里写错了下标）。 */
static int m_gemm_forms(void) {
    const int CAP = 6000;
    float *bufA = (float *)malloc(sizeof(float) * CAP), *bufB = (float *)malloc(sizeof(float) * CAP);
    float *Cref = (float *)malloc(sizeof(float) * 4096);
    RNG r; rng_seed(&r, 5);
    for (int i = 0; i < CAP; i++) { bufA[i] = rng_uniform_range(&r, -.5f, .5f); bufB[i] = rng_uniform_range(&r, -.5f, .5f); }
    int Ms[] = {8, 17, 33}, Ns[] = {8, 16, 33}, Ks[] = {8, 20, 33};
    int bad = 0, cases = 0;
    for (unsigned mi = 0; mi < 3; mi++) for (unsigned ni = 0; ni < 3; ni++) for (unsigned ki = 0; ki < 3; ki++) {
        int m = Ms[mi], n = Ns[ni], k = Ks[ki];
        for (int tA = 0; tA <= 1; tA++) for (int tB = 0; tB <= 1; tB++) {
            int arows = tA ? k : m, acols = tA ? m : k;
            int brows = tB ? n : k, bcols = tB ? k : n;
            for (int sty = 0; sty < 3; sty++) {           /* 0 紧凑 1 行距加缝 2 另一轴广播(s0=0) */
                int a0 = sty == 0 ? acols : (sty == 1 ? acols + 3 : 0), a1 = 1;
                int b0 = sty == 0 ? bcols : (sty == 1 ? bcols + 3 : 0), b1 = 1;
                if (sty == 2 && tB == 0) continue;        /* B 广播沿行：留给转置形态测 */
                if ((long)(arows - 1) * a0 + (acols - 1) * a1 >= CAP) continue;
                if ((long)(brows - 1) * b0 + (bcols - 1) * b1 >= CAP) continue;
                Tensor *A = tensor_view_from(bufA, arows, acols, a0, a1);
                Tensor *B = tensor_view_from(bufB, brows, bcols, b0, b1);
                if (!A || !B) { printf("SEED-BUG: 合法视图被拒 (sty=%d)\n", sty); bad = 1; continue; }
                Tensor *C = tensor_create(2, (int[2]){m, n});
                float fill = 9.87654f;
                for (int i = 0; i < m * n; i++) C->data[i] = fill;
                q_gemm(A, tA, B, tB, 1.f, 0.f, C);
                int wrote = chk_written(C->data, m * n, fill);
                double md = 0;
                for (int i = 0; i < m; i++) for (int j = 0; j < n; j++) {
                    double sum = 0;
                    for (int p = 0; p < k; p++) {
                        int ar = tA ? p : i, ac = tA ? i : p;
                        int br = tB ? j : p, bc = tB ? p : j;
                        sum += (double)bufA[(long)ar * a0 + (long)ac * a1] * (double)bufB[(long)br * b0 + (long)bc * b1];
                    }
                    Cref[(long)i * n + j] = (float)sum;
                }
                for (int i = 0; i < m * n; i++) { double d = fabs((double)C->data[i] - (double)Cref[i]); if (d > md) md = d; }
                cases++;
                if (!wrote) { printf("SEED-BUG: GEMM 合法形态未写输出 m=%d n=%d k=%d tA=%d tB=%d sty=%d\n", m, n, k, tA, tB, sty); bad = 1; }
                else if (md > 1e-4 * k) { printf("SEED-BUG: GEMM maxabs=%.5g (m=%d n=%d k=%d tA=%d tB=%d sty=%d)\n", md, m, n, k, tA, tB, sty); bad = 1; }
                tensor_free(A); tensor_free(B); tensor_free(C);
            }
        }
    }
    printf("GEMM 4 形态 × 紧凑/加缝/广播视图 共 %d 组（vs double 参考）%s\n", cases, bad ? "FAIL" : "ok");
    free(bufA); free(bufB); free(Cref);
    return bad;
}
/* ---------- (3) v9(B1) 的 NaN 语义唯一定义点：4 种广播形态必须同一答案 ---------- */
static Tensor *dup_local_(const Tensor *t) {
    Tensor *d = tensor_create(t->ndim, t->shape);
    memcpy(d->data, t->data, sizeof(float) * (size_t)t->size);
    return d;
}
static Tensor *dp(const Tensor *t) {                     /* 每形态独立副本，防 Leaf 复用 */
    Tensor *d = tensor_create(t->ndim, t->shape);
    memcpy(d->data, t->data, sizeof(float) * (size_t)t->size);
    return d;
}
static int m_binop_nan(void) {
    int bad = 0;
    float av[6] = {NAN, 2.f, -3.f, 4.f, NAN, 6.f};
    Tensor *A = tensor_create(2, (int[2]){2, 3});
    for (int i = 0; i < 6; i++) A->data[i] = av[i];
    /* 形态 1：同形（走骨架 1） */
    Tensor *B1 = tensor_create(2, (int[2]){2, 3});
    for (int i = 0; i < 6; i++) B1->data[i] = 1.f;
    Var *y1 = q_maximum(var_input(A), var_input(B1));
    /* 形态 2：标量广播（q_maximum(A, 标量张量)：形状 [1,1]） */
    Tensor *B2 = tensor_create(2, (int[2]){1, 1}); B2->data[0] = 1.f;
    Var *y2 = q_maximum(var_input(dp(A)), var_input(B2));
    /* 形态 3：行广播 [1,3]、形态 4：列广播 [2,1] */
    Tensor *B3 = tensor_create(2, (int[2]){1, 3}); for (int i = 0; i < 3; i++) B3->data[i] = 1.f;
    Var *y3 = q_maximum(var_input(dp(A)), var_input(B3));
    Tensor *B4 = tensor_create(2, (int[2]){2, 1}); for (int i = 0; i < 2; i++) B4->data[i] = 1.f;
    Var *y4 = q_maximum(var_input(dp(A)), var_input(B4));
    if (!y1 || !y2 || !y3 || !y4) { printf("SEED-BUG: 合法广播被拒\n"); return 1; }
    for (int f = 0; f < 3; f++) {
        Var *y = f == 0 ? y2 : (f == 1 ? y3 : y4);
        for (int i = 0; i < 6; i++)
            if ((isnan(y1->data->data[i]) != isnan(y->data->data[i])) ||
                (!isnan(y1->data->data[i]) && y1->data->data[i] != y->data->data[i])) {
                printf("SEED-BUG: maximum 广播形态 %d 在 [%d] 与同形结果不一致（%g vs %g）\n",
                       f + 2, i, y1->data->data[i], y->data->data[i]);
                bad = 1;
            }
    }
    if (!isnan(y1->data->data[0])) { printf("SEED-BUG: 同形路径 NaN 未传播\n"); bad = 1; }
    /* minimum 同检查 */
    Var *z1 = q_minimum(var_input(A), var_input(B1));
    if (z1 && !isnan(z1->data->data[0])) { printf("SEED-BUG: minimum 同形 NaN 未传播\n"); bad = 1; }
    printf("binary_fwd 4 骨架 NaN 语义一致 %s\n", bad ? "FAIL" : "ok");
    return bad;
}

/* ---------- (4) v9(D9) det_acc 块号化的边角：rows 不整除 / rows<槽 / 单行 ----------
 * 同事把这处从 thread-id 改成显式块号（base=rows/nslots, rem=rows%nslots），
 * 声称「槽号与旧实现逐一相等 ⇒ 结果逐位一致」。这里的行数覆盖他没列的边角。 */
static int m_dacc_edges(void) {
    int bad = 0;
    int rows[] = {1, 2, 3, 5, 7, 8, 9, 16, 17};
    for (unsigned ri = 0; ri < sizeof rows / sizeof *rows; ri++) {
        int N = rows[ri];
        for (int th = 1; th <= 4; th += (th < 2 ? 1 : 2)) {
            char env[32]; snprintf(env, sizeof env, "%d", th);
#ifdef _OPENMP
            omp_set_num_threads(th);
#endif
            /* LayerNorm 反向（gamma/beta 跨行归约，det_acc 主用户） */
            int sh[2] = {N, 8};
            Tensor *A = tensor_create(2, sh), *Gm = tensor_create(1, (int[1]){8}), *Bt = tensor_create(1, (int[1]){8});
            Tensor *D = tensor_create(2, sh);
            RNG r; rng_seed(&r, 900 + N);
            for (int i = 0; i < A->size; i++) A->data[i] = rng_uniform_range(&r, -2.f, 2.f);
            for (int i = 0; i < 8; i++) { Gm->data[i] = 1.f; Bt->data[i] = 0.f; }
            for (int i = 0; i < D->size; i++) D->data[i] = rng_uniform_range(&r, -1.f, 1.f);
            Var *x = var_input(dup_local_(A)), *g = var_input(dup_local_(Gm)), *b = var_input(dup_local_(Bt));
            var_backward(q_sum(q_mul(q_layernorm(x, g, b, 8, 1e-5f), var_input(dup_local_(D))), (int[2]){0, 1}, 2));
            static float refG[8], refB[8], refA[8 * 64];
            unsigned long long h1 = 0, h2 = 0;
            for (int i = 0; i < 8; i++) refG[i] = g->grad->data[i];
            for (int i = 0; i < 8; i++) refB[i] = b->grad->data[i];
            memcpy(refA, x->grad->data, sizeof(float) * x->grad->size);
            /* 第二次跑（同线程数内自洽 + 与第一次跨次一致） */
            Var *x2 = var_input(dup_local_(A)), *g2 = var_input(dup_local_(Gm)), *b2 = var_input(dup_local_(Bt));
            var_backward(q_sum(q_mul(q_layernorm(x2, g2, b2, 8, 1e-5f), var_input(dup_local_(D))), (int[2]){0, 1}, 2));
            int same = 1;
            for (int i = 0; i < 8; i++) { if (refG[i] != g2->grad->data[i]) same = 0; if (refB[i] != b2->grad->data[i]) same = 0; }
            for (int i = 0; i < x2->grad->size; i++) if (refA[i] != x2->grad->data[i]) same = 0;
            if (!same) { printf("SEED-BUG: LN 反向 rows=%d thr=%d 非确定\n", N, th); bad = 1; }
            (void)h1; (void)h2;
            tensor_free(A); tensor_free(Gm); tensor_free(Bt); tensor_free(D);
        }
    }
    printf("det_acc 块号化边角（rows×threads 全组合自洽）%s\n", bad ? "FAIL" : "ok");
    return bad;
}

int main(int argc, char **argv) {
    static const char *ALL[] = {"t2d", "gemm-forms", "binop-nan", "dacc-edges", 0};
    if (argc < 2) { for (int i = 0; ALL[i]; i++) printf("%s\n", ALL[i]); return 0; }
    if (!strcmp(argv[1], "modes")) { for (int i = 0; ALL[i]; i++) printf("%s\n", ALL[i]); return 0; }
    const char *m = argv[1];
    if (!strcmp(m, "t2d")) return m_t2d();
    if (!strcmp(m, "gemm-forms")) return m_gemm_forms();
    if (!strcmp(m, "binop-nan")) return m_binop_nan();
    if (!strcmp(m, "dacc-edges")) return m_dacc_edges();
    fprintf(stderr, "unknown mode %s\n", m);
    return 2;
}
