import sys
f = 'tools/qselfcheck2.c'
s = open(f).read()

probe = r'''
/* ---------------- P24 裸指针算子守卫（v8 H6/H7/H8/H10/H11 的回归锁） ----------------
 * 两类断言都要有：
 *   a) 非法输入 → NULL（不许段错误、不许 OOB——配合 ASAN 运行才是完整证明）
 *   b) 合法输入 → 正常产出（防止守卫“矫枉过正”把合法路径也挡掉）         */
static void p24(void) {
    int bad = 0;
    /* a1: q_normalize 1 维输入拒绝；2 维合法 */
    {
        float m2[3] = {1, 2, 3}, sd[3] = {1, 1, 1};
        Tensor *X1 = tensor_create(1, (int[1]){4});  for (int i = 0; i < 4; i++) X1->data[i] = (float)i;
        if (q_normalize(var_input(X1), m2, sd, 1) != NULL) {
            bad++;   /* 1 维被接受 = 旧 OOB 行为复活 */
        }
        Tensor *X2 = tensor_create(2, (int[2]){4, 3});
        for (int i = 0; i < 12; i++) X2->data[i] = (float)i;
        Var *okv = q_normalize(var_input(X2), m2, sd, 1);
        if (!okv) bad += 10;                       /* 合法 2D 被拒绝 = 矫枉过正 */
        else {
            for (int c = 0; c < 3; c++) {
                float e0 = (X2->data[0 * 3 + c] - m2[c]) / (sd[c] + 1e-8f);
                if (fabsf(okv->data->data[0 * 3 + c] - e0) > 1e-6f) bad += 100;
            }
            var_clear_graph(okv);
        }
    }
    /* a2: q_kan 网格不足拒绝；达标合法 */
    {
        int N = 8, IN = 3, OUT = 2, G = 4, K = 3, NG = G + 2 * K + 2;
        Tensor *x = tensor_create(2, (int[2]){N, IN});
        Tensor *W = tensor_create(3, (int[3]){OUT, IN, G + K});
        float *grid = (float *)malloc(sizeof(float) * NG * IN);
        for (int i = 0; i < NG * IN; i++) grid[i] = -2.0f + 4.0f * (i % NG) / (float)(NG - 1);
        Var *xx = var_input(x), *ww = var_param(W, "kw");
        if (q_kan(xx, ww, G, K, grid, NG - 1) != NULL) bad += 1000;   /* 短网格必须拒 */
        Var *yv = q_kan(xx, ww, G, K, grid, NG);
        if (!yv) bad += 2000;                                          /* 达标须通过 */
        else var_clear_graph(yv);
        free(grid);
    }
    /* a3: flash_attn 形状守卫（B/H/D 不一致拒绝；一致通过） */
    {
        Tensor *Q = tensor_create(4, (int[4]){1, 2, 4, 6});
        Tensor *Kk = tensor_create(4, (int[4]){1, 2, 4, 6});
        Tensor *V  = tensor_create(4, (int[4]){1, 3, 4, 6});   /* H 不一致 */
        RNG r = rng_create(91);
        for (long i = 0; i < Q->size; i++) Q->data[i] = rng_normal(&r) * 0.2f;
        for (long i = 0; i < Kk->size; i++) Kk->data[i] = rng_normal(&r) * 0.2f;
        for (long i = 0; i < V->size;  i++) V->data[i]  = rng_normal(&r) * 0.2f;
        if (q_flash_attn(var_input(Q), var_input(Kk), var_input(V), 0.2f, 1) != NULL) bad += 5000;
        Tensor *V2 = tensor_create(4, (int[4]){1, 2, 4, 6});
        for (long i = 0; i < V2->size; i++) V2->data[i] = rng_normal(&r) * 0.2f;
        Var *av = q_flash_attn(var_input(Q), var_input(Kk), var_input(V2), 0.2f, 1);
        if (!av) bad += 9000; else var_clear_graph(av);
    }
    /* a4: random_flip rng=NULL */
    {
        Tensor *A = tensor_create(2, (int[2]){2, 4});
        Var *fv = q_random_flip(var_input(A), 1, 0.5f, NULL);
        if (!fv) bad += 11000;           /* NULL-rng 必须安全返回（不翻转但可用） */
        /* 恒等钩子语义锁定（v8 文档化） */
        if (fv && fv->data->data != A->data) { }  /* 返回同 Var 或等值均可，不约束指针身份 */
    }
    /* a5: one_hot 非正维 */
    {
        int idx[2] = {0, 1};
        if (q_one_hot(idx, 0, 4) != NULL) bad += 21000;
        if (q_one_hot(idx, 2, -3) != NULL) bad += 31000;
        Var *oh = q_one_hot(idx, 2, 3);
        if (!oh || oh->data->data[0 * 3 + 0] != 1.0f || oh->data->data[1 * 3 + 1] != 1.0f) bad += 41000;
        var_free(oh);   /* 叶子 persistent=1，需显式摘除 */
    }
    report("P24-rawptr-guards", bad == 0, "bad=%d", bad);
}

'''

# 注入到 main 之前与调度
main_idx = s.index('int main(int argc, char **argv) {')
s = s[:main_idx] + probe + s[main_idx:]
s = s.replace('''    T("p23", p23());
''', '''    T("p23", p23());
    T("p24", p24());
''', 1)
s = s.replace('    printf("SUMMARY|%d probes|%d failed\\n", g_probes, g_failed);',
              '    printf("SUMMARY|%d probes|%d failed\\n", g_probes, g_failed);', 1)
open(f, 'w').write(s)
print('P24 inserted')
