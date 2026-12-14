#!/usr/bin/env python3
# F 批（P0）：tensor_copy 的非连续路径下标分解错误 ⇒ 视图拷贝既算错又越界读。
# 复现：/tmp/tc 风格最小例（view stride {1,10} 的 10x10 转置视图）→ ASan heap-buffer-overflow READ
#       且 dst[99] != pool[99..]（转置语义错）。锁模式：tools/qgate6.c 的 copy-view。
import io, sys
BASE = "/workspace/3ae63754-5e9b-40bc-a26f-2a7f62e97428/work/quanta/"
F = BASE + "src/q_tensor.c"; Q = BASE + "tools/qgate6.c"
s = io.open(F, encoding="utf-8").read()

old = """    /* 非连续：按标准行主序逻辑下标拆解，再分别映射到两侧 stride */
    int idx[Q_MAX_DIM];
    for (long lin = 0; lin < dst->size; lin++) {
        long r = lin;
        for (int i = dst->ndim - 1; i >= 0; i--) { idx[i] = (int)(r / stds[i]); r %= stds[i]; }
        int doff = 0, soff = 0;
        for (int i = 0; i < dst->ndim; i++) {
            doff += idx[i] * dst->stride[i];
            soff += idx[i] * src->stride[i];
        }
        dst->data[doff] = src->data[soff];
    }"""
new = """    /* 非连续：按标准行主序逻辑下标拆解，再分别映射到两侧 stride。
     * F98（本批 P0，实测 ASan heap-buffer-overflow READ + 结果错）：旧拆解写成
     *   「从末轴往前 idx[i] = r / stds[i]; r %= stds[i]」——那不是行主序分解。
     *   以 shape {10,10}（stds {10,1}）为例：末轴先算得 idx[1] = lin/1 = 0..99，
     *   然后 r %= 1 归零、idx[0] 恒为 0，于是 soff 最大到 99*stride[1] ——
     *   对转置视图 {1,10} 就是 990，越界约 10 倍张量大小；拷贝内容也完全错位。
     *   正确分解必须同时用 stride 与 shape：idx[i] = (lin / stds[i]) % shape[i]
     *   ——与本文件 tensor_decomp() 同式（那才是全库唯一正确的行主序拆解）。 */
    for (long lin = 0; lin < dst->size; lin++) {
        int idx[Q_MAX_DIM];
        tensor_decomp(dst, lin, idx);
        int doff = 0, soff = 0;
        for (int i = 0; i < dst->ndim; i++) {
            doff += idx[i] * dst->stride[i];
            soff += idx[i] * src->stride[i];
        }
        dst->data[doff] = src->data[soff];
    }"""
assert s.count(old) == 1, "tensor_copy 锚点未命中"
s = s.replace(old, new)
io.open(F, "w", encoding="utf-8").write(s)

# ---- 锁：qgate6 增加 copy-view 模式（视图 vs 期望值逐元素核对 + OOB 由 ASan 抓） ----
q = io.open(Q, encoding="utf-8").read()
anchor = "static int m_conv1d_viewW(void) {"
mode = '''/* F98：非连续（转置/置换）视图的 tensor_copy 必须 (1) 不越界 (2) 逐元素等于手工映射。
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
        if (!v) { printf("SEED-BUG: 合法视图被拒 case%d\\n", ci); bad = 1; continue; }
        Tensor *d = tensor_create(2, sh);
        if (tensor_copy(d, v) != 0) { printf("SEED-BUG: copy 被拒 case%d\\n", ci); bad = 1; tensor_free(v); tensor_free(d); continue; }
        int ok = 1;
        for (int i = 0; i < 10; i++)
            for (int j = 0; j < 10; j++)
                if (d->data[i * 10 + j] != pool->data[(i * st[0] + j * st[1])]) ok = 0;
        if (!ok) { printf("SEED-BUG: case%d 视图拷贝内容错\\n", ci); bad = 1; }
        FNV = 0; hxu(d->data, sizeof(float) * 100);
        unsigned long long hd = FNV;
        FNV = 0;
        for (int i = 0; i < 10; i++) for (int j = 0; j < 10; j++) hx((unsigned long long)pool->data[i * st[0] + j * st[1]]);
        if (hd != FNV) { printf("SEED-BUG: case%d 哈希与参考映射不符\\n", ci); bad = 1; }
        tensor_free(d); tensor_free(v);
    }
    printf("copy-view %s\\n", bad ? "FAIL" : "ok");
    return bad;
}
'''
assert q.count(anchor) == 1
q = q.replace(anchor, mode + anchor)
q = q.replace('''        {"conv1d-pair", m_conv1d_pair}, {"gn-view", m_gn_view},''',
              '''        {"conv1d-pair", m_conv1d_pair}, {"gn-view", m_gn_view}, {"copy-view", m_copy_view},''')
io.open(Q, "w", encoding="utf-8").write(q)
print("F 批：tensor_copy 分解修正 + copy-view 锁已加")
