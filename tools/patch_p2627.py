f = 'tools/qselfcheck2.c'
s = open(f).read()
probe = r'''
/* ---------------- P26 KV-cache 容量边界 ---------------- */
static void p26(void) {
    int bad = 0;
    GenModel *m = gen_model_new(32, 4, 64, 1, 24, 10000.f, 11);
    if (!m) { report("P26-kv-capacity", 0, "nomodel"); return; }
    KVCache *c = gen_kvcache_new(1, 4, 8, 4);   /* cap=4 */
    if (!c) { bad += 10; }
    float x[32]; RNG r = rng_create(5);
    for (int i = 0; i < 32; i++) x[i] = rng_normal(&r) * 0.2f;
    float lg[24];
    KVCache *cs[1] = { c };
    int rc_ok0 = gen_step(m, cs, 1, x, 1, 0, lg);           /* 0..3 合法 */
    int rc_ok3 = gen_step(m, cs, 1, x, 1, 1, lg);
    int rc_ok4 = gen_step(m, cs, 1, x, 1, 2, lg);           /* 用 pos=2（cache len 自动推进）*/
    (void)rc_ok0; (void)rc_ok3;
    /* 第 4 步应仍可；第 5 步必须 -1（满），且不得越写 */
    int steps = 0, rc_last = 0;
    gen_kvcache_reset(c);
    for (int t = 0; t < 8; t++) {
        rc_last = gen_step(m, cs, 1, x, 1, t, lg);
        if (rc_last != 0) { steps = t; break; }
        steps = t + 1;
    }
    if (!(steps == 4)) bad += 100;                          /* 语义：容量 4 → 第 5 步拒绝 */
    (void)rc_ok4;
    gen_kvcache_free(c);
    /* 零/负容量与空指针 */
    if (gen_kvcache_new(1, 4, 8, 0) != NULL) bad += 1000;   /* 0 cap 应拒绝或安全 */
    if (gen_step(NULL, cs, 1, x, 1, 0, lg) == 0) bad += 10000;  /* NULL 模型必须非 0 */
    gen_model_free(m);
    report("P26-kv-capacity", bad == 0, "bad=%d steps_to_full=%d", bad, steps);
}

/* ---------------- P27 单 Var 序列化往返 ---------------- */
static void p27(void) {
    int bad = 0;
    Tensor *t = tensor_create(2, (int[2]){3, 4});
    RNG r = rng_create(21);
    for (long i = 0; i < 12; i++) t->data[i] = rng_normal(&r);
    Var *v = var_param(t, "single");
    if (q_save_var(v, "/tmp/qw_v.bin") != 0) bad += 1;
    else {
        Tensor *t2 = tensor_create(2, (int[2]){3, 4});
        Var *v2 = var_param(t2, "single");
        if (q_load_var(v2, "/tmp/qw_v.bin") != 0) bad += 10;
        else if (memcmp(t2->data, t->data, sizeof(float) * 12) != 0) bad += 100;
        var_free(v2);
    }
    /* 形状不符必须拒绝（不截断/不错读） */
    {
        Tensor *t3 = tensor_create(2, (int[2]){4, 3});
        Var *v3 = var_param(t3, "single");
        if (q_load_var(v3, "/tmp/qw_v.bin") == 0) bad += 1000;   /* 3×4 vs 4×3：必须失败 */
        var_free(v3);
    }
    /* 缺失文件与损坏文件 */
    if (q_load_var(v, "/tmp/qw_nonexistent_42.bin") == 0) bad += 10000;
    var_free(v);
    report("P27-var-roundtrip", bad == 0, "bad=%d", bad);
}

'''
mi = s.index('int main(int argc, char **argv) {')
s = s[:mi] + probe + s[mi:]
s = s.replace('''    T("p25", p25());
''', '''    T("p25", p25());
    T("p26", p26());
    T("p27", p27());
''', 1)
# include 需要 q_generate.h 与 q_io.h — 已 include q_io? 检查
if '#include "q_generate.h"' not in s:
    s = s.replace('#include "q_io.h"', '#include "q_io.h"\n#include "q_generate.h"', 1)
open(f, 'w').write(s)
print('P26/P27 added')
