#!/usr/bin/env python3
# E 批：归一化族「已建 stride 校正副本、却仍按扁平下标读原张量」⇒ 视图输入静默算错。
#      统一改为读 c->x（stride 感知副本），并补 gamma/beta 长度契约；
#      qgate6 的 gn-view 改为「视图 vs 物化」语义等价判据。
import io, sys
BASE = "/workspace/3ae63754-5e9b-40bc-a26f-2a7f62e97428/work/quanta/"
bad = 0
def load(p): return io.open(BASE + p, encoding="utf-8").read()
B = {"o": load("src/q_ops.c"), "q": load("tools/qgate6.c")}
def rep(key, old, new, tag, cnt=1):
    global bad
    got = B[key].count(old)
    if got != cnt:
        print("MISS %-26s got=%d want=%d <<%s>>" % (tag, got, cnt, old.strip()[:30])); bad += 1; return
    B[key] = B[key].replace(old, new); print("ok   " + tag)

# ---------- E95 group_norm：读校正副本 + 仿射长度 ----------
rep("o", """    c->x = tensor_create(A->data->ndim, A->data->shape);
    tensor_copy(c->x, A->data);
    int Cg = C / G;""",
"""    c->x = tensor_create(A->data->ndim, A->data->shape);
    tensor_copy(c->x, A->data);            /* stride 感知：视图输入的校正副本 */
    /* E95（B 审计 P1-24 + qgate6:gn-view）：下面整段按 `(n*C+c)*spatial+s` 扁平索引，
     *   却读 A->data（视图时那是错的元素位）——c->x 已经是 stride 正确的副本，
     *   改读它即可让「视图输入」与「物化输入」给出逐位相同的结果（不加任何使用限制）。 */
    if (gamma && gamma->data && gamma->data->size < C) {
        fprintf(stderr, "quanta[ERROR]: q_group_norm gamma 长度 %d < C=%d\\n", gamma->data->size, C); return NULL; }
    if (beta && beta->data && beta->data->size < C) {
        fprintf(stderr, "quanta[ERROR]: q_group_norm beta 长度 %d < C=%d\\n", beta->data->size, C); return NULL; }
    const float *xs = c->x->data;
    int Cg = C / G;""", "gn copy + gamma/beta contract")
rep("o", """                    int idx = ((n * C + g * Cg + cidx) * spatial) + s;
                    float v = A->data->data[idx];
                    sum += v; sum2 += v * v;""",
"""                    int idx = ((n * C + g * Cg + cidx) * spatial) + s;
                    float v = xs[idx];                              /* E95：读校正副本 */
                    sum += v; sum2 += v * v;""", "gn stats from copy")
rep("o", """                    out->data[idx] = gm * (A->data->data[idx] - mean) * invstd + bt;""",
"""                    out->data[idx] = gm * (xs[idx] - mean) * invstd + bt;   /* E95 */""",
 "gn norm from copy")

# ---------- E96 rmsnorm / layernorm：先做 stride 感知拷贝，再读副本 ----------
rep("o", """    int outer = A->data->size / D;
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < outer; r++) {
        float ss = 0;
        for (int j = 0; j < D; j++) { float v = A->data->data[r * D + j]; ss += v * v; c->x->data[r * D + j] = v; }
        float inv = 1.0f / sqrtf(ss / D + eps);
        for (int j = 0; j < D; j++)
            out->data[r * D + j] = A->data->data[r * D + j] * inv * gamma->data->data[j];
    }""",
"""    int outer = A->data->size / D;
    /* E96（同 E95）：旧实现用扁平读同时「算统计」与「填 c->x」——视图输入下两件事都错。
     *   先 tensor_copy（stride 感知）建立校正副本，统计与输出一律读副本。 */
    tensor_copy(c->x, A->data);
    const float *xr = c->x->data;
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < outer; r++) {
        float ss = 0;
        for (int j = 0; j < D; j++) { float v = xr[r * D + j]; ss += v * v; }
        float inv = 1.0f / sqrtf(ss / D + eps);
        for (int j = 0; j < D; j++)
            out->data[r * D + j] = xr[r * D + j] * inv * gamma->data->data[j];
    }""", "rmsnorm stride-aware copy")
rep("o", """    int outer = A->data->size / D;
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < outer; r++) {
        float mean = 0;
        for (int j = 0; j < D; j++) { float v = A->data->data[r * D + j]; mean += v; c->x->data[r * D + j] = v; }
        mean /= D;
        float var = 0;
        for (int j = 0; j < D; j++) { float d = A->data->data[r * D + j] - mean; var += d * d; }
        float invstd = 1.0f / sqrtf(var / D + eps);
        for (int j = 0; j < D; j++) {
            float xhat = (A->data->data[r * D + j] - mean) * invstd;""",
"""    int outer = A->data->size / D;
    tensor_copy(c->x, A->data);                     /* E96：stride 感知校正副本 */
    const float *xr = c->x->data;
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < outer; r++) {
        float mean = 0;
        for (int j = 0; j < D; j++) { float v = xr[r * D + j]; mean += v; }
        mean /= D;
        float var = 0;
        for (int j = 0; j < D; j++) { float d = xr[r * D + j] - mean; var += d * d; }
        float invstd = 1.0f / sqrtf(var / D + eps);
        for (int j = 0; j < D; j++) {
            float xhat = (xr[r * D + j] - mean) * invstd;""", "layernorm stride-aware copy")

# ---------- E97 qgate6：gn-view 改为「视图 vs 物化」语义等价 ----------
i = B["q"].index("/* D94：非连续输入进 group_norm"); j = B["q"].index("static int m_conv1d_viewW(void)", i)
B["q"] = B["q"][:i] + '''/* D94/E95：同一逻辑张量的「视图输入」与「物化输入」必须给出逐位相同的前向与反向。
 * 视图 [2,3,5,4] 取自一个 [2,5,3,4] 的池（stride 置换，逻辑值一致）。 */
static int m_gn_view(void) {
    int ps[4] = {2, 5, 3, 4};                       /* 池 */
    int vs[4] = {2, 3, 5, 4};                      /* 视图形状 */
    int st[4] = {60, 4, 20, 1};
    Tensor *pool = mkT(4, ps, 301, 1.f);
    Tensor *vw = tensor_view(pool, 4, vs, st, 0);
    if (!vw) { printf("SEED-BUG: 合法视图被 tensor_view 拒\\n"); return 1; }
    Tensor *mat = tensor_create(4, vs);
    if (tensor_copy(mat, vw) != 0) { printf("SEED-BUG: tensor_copy 失败\\n"); return 1; }
    int ax[4] = {0, 1, 2, 3};
    unsigned long long hh[4];
    for (int k = 0; k < 2; k++) {
        Var *x = vi(k ? vw : mat), *g = vi(mkT(1, (int[1]){3}, 302, 1.f)), *bt = vi(mkT(1, (int[1]){3}, 303, .5f));
        Var *gg = vi(mkT(4, vs, 304, 1.f));
        Var *y = q_group_norm(x, 3, g, bt, 1e-5f);
        if (!y) { printf("SEED-BUG: group_norm 拒绝合法输入（mat=%d）\\n", k); return 1; }
        var_backward(q_sum(q_mul(y, gg), ax, 4));
        FNV = 0;
        hxu(y->data->data, sizeof(float) * (size_t)y->data->size);
        hxu(x->grad->data, sizeof(float) * (size_t)x->data->size);
        hh[k * 2] = FNV;
        FNV = 0;
        hxu(g->grad->data, sizeof(float) * 3); hxu(bt->grad->data, sizeof(float) * 3);
        hh[k * 2 + 1] = FNV;
    }
    printf("gn view==mat: fwd/grad %016llx vs %016llx | g/b %016llx vs %016llx\\n", hh[0], hh[1], hh[2], hh[3]);
    (void)ax;
    return (hh[0] == hh[1] && hh[2] == hh[3]) ? 0 : 1;
}
''' + B["q"][j:]
rep("q", '''    printf("gn view: 非连续已拒 / 连续正常（out0=%g）\\n", y2->data->data[0]);''', '''    printf("placeholder\\n");''', "legacy gn text gone (expected)")

for k, p in (("o", "src/q_ops.c"), ("q", "tools/qgate6.c")):
    io.open(BASE + p, "w", encoding="utf-8").write(B[k])
print("E 批完成；MISS=%d" % bad)
