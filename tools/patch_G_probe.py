#!/usr/bin/env python3
# G 批：修 qgate6 自己的 4 处量具错误（今天第 4~7 次「假 bug」，全部记入账本）
#   1) copy-view：期望值用 float→unsigned long long 截断哈希，与按位哈希永远不等
#   2) gn-view  ：视图几何最远偏移 151 已越出源（库正确拒绝），期望写错
#   3) conv1d-pair：用「裸 memcpy 副本」冒充视图（丢 stride）⇒ 喂进去的是另一份数据
#   4) flip-view ：期望式按连续张量写，但输入是转置视图
import io, sys
BASE = "/workspace/3ae63754-5e9b-40bc-a26f-2a7f62e97428/work/quanta/"
Q = BASE + "tools/qgate6.c"
s = io.open(Q, encoding="utf-8").read()
bad = 0
def rep(old, new, tag):
    global s, bad
    if s.count(old) != 1:
        print("MISS %-24s got=%d <<%s>>" % (tag, s.count(old), old.strip()[:30])); bad += 1; return
    s = s.replace(old, new); print("ok   " + tag)

# ---- 1) copy-view：期望值改成「同法按位哈希」 ----
rep("""        FNV = 0; hxu(d->data, sizeof(float) * 100);
        unsigned long long hd = FNV;
        FNV = 0;
        for (int i = 0; i < 10; i++) for (int j = 0; j < 10; j++) hx((unsigned long long)pool->data[i * st[0] + j * st[1]]);
        if (hd != FNV) { printf("SEED-BUG: case%d 哈希与参考映射不符\\n", ci); bad = 1; }""",
"""        /* 期望侧必须用**同一按位哈希**（旧写法把 float 直接转成 unsigned long long，
         * 负数与小数全被截成 0 ⇒ 永远不等，是我自己的错）。 */
        float exp[100];
        for (int i = 0; i < 10; i++) for (int j = 0; j < 10; j++) exp[i * 10 + j] = pool->data[i * st[0] + j * st[1]];
        FNV = 0; hxu(d->data, sizeof(float) * 100); unsigned long long hd = FNV;
        FNV = 0; hxu(exp, sizeof(float) * 100);
        if (hd != FNV) { printf("SEED-BUG: case%d 哈希与参考映射不符\\n", ci); bad = 1; }""", "copy-view hash")

# ---- 2) gn-view：换成真正合法的置换视图（最远偏移在源内） ----
rep("""static int m_gn_view(void) {
    int ps[4] = {2, 5, 3, 4};                       /* 池 */
    int vs[4] = {2, 3, 5, 4};                      /* 视图形状 */
    int st[4] = {60, 4, 20, 1};
    Tensor *pool = mkT(4, ps, 301, 1.f);
    Tensor *vw = tensor_view(pool, 4, vs, st, 0);
    if (!vw) { printf("SEED-BUG: 合法视图被 tensor_view 拒\\n"); return 1; }""",
"""static int m_gn_view(void) {
    /* 池 [2,3,4,5]（size=120，标准 stride {60,20,5,1}）；
     * 视图取形状 {2,3,4,5} 而 stride {60,1,15,3}（轴置换后的合法布局）：
     *   最远可达偏移 = 1*60 + 2*1 + 3*15 + 4*3 = 119 < 120 ⇒ 合法且**非连续**。
     * （旧版把形状/stride 配成 {2,3,5,4}/{60,4,20,1} ⇒ 最远 151 越界，库拒绝是对的。） */
    int ps[4] = {2, 3, 4, 5};
    int vs[4] = {2, 3, 4, 5};
    int st[4] = {60, 1, 15, 3};
    Tensor *pool = mkT(4, ps, 301, 1.f);
    Tensor *vw = tensor_view(pool, 4, vs, st, 0);
    if (!vw) { printf("SEED-BUG: 合法视图被 tensor_view 拒\\n"); return 1; }""", "gn-view geometry")

# ---- 3) conv1d-pair：视图必须用 stride 感知副本（clone_logical），不是裸 memcpy ----
rep("""            Var *A = vi(mkT(3, as, 122, 1.f)), *W = vi(dup_local_(Ws)), *b = vi(mkT(1, bs, 123, .3f));""",
"""            /* 关键：视图必须用 **stride 感知** 的 clone_logical 复损；旧写法 dup_local_ 是
             *   裸 memcpy，会把「隔行取样」的视图按池的前 36 个 float 传进去 ⇒ 两者本就是
             *   不同数据，比对毫无意义（我的第 6 次量具错）。 */
            Var *A = vi(mkT(3, as, 122, 1.f)), *W = vi(clone_logical(Ws)), *b = vi(mkT(1, bs, 123, .3f));""",
 "conv1d-pair uses stride-aware clone")
rep("""            Var *y = q_conv1d_causal(A, W, b, 3);
            (void)target;""",
"""            Var *y = q_conv1d_causal(A, W, b, 3);
            (void)target;   /* 同一 shape 只跑一次 conv1d；第二重循环保留给后续算子扩展 */""",
 "note")

# ---- 4) flip-view：期望按视图语义写 ----
rep("""    int ok = 1;
    for (int i = 0; i < 10; i++)
        for (int j = 0; j < 10; j++)
            if (out->data->data[i * 10 + j] != src->data[(9 - i) * 10 + j]) ok = 0;
    printf("flip-view %s\\n", ok ? "correct" : "WRONG result");""",
"""    /* 输入是转置视图 v[i][j] = pool[j*10 + i]（stride {1,10}）。沿 dim0 翻转：
     *   out[i][j] = v[9-i][j] = pool[j*10 + (9-i)]。
     * 旧期望式写成 pool[(9-i)*10 + j] 只对**连续**输入成立 ⇒ 我把自己造的错当库的错（第 7 次）。 */
    int ok = 1;
    for (int i = 0; i < 10; i++)
        for (int j = 0; j < 10; j++)
            if (out->data->data[i * 10 + j] != src->data[j * 10 + (9 - i)]) ok = 0;
    printf("flip-view %s\\n", ok ? "correct" : "WRONG result");""", "flip-view expectation")
io.open(Q, "w", encoding="utf-8").write(s)
print("G 批完成；MISS=%d" % bad)
sys.exit(1 if bad else 0)
