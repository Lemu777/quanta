#!/usr/bin/env python3
# B3：B2 两处未落地项 —— 13 处横截面 dim 上界（按行定位，避开子串计数歧义）
#      + Muon scratch realloc 判空（锚点按实际缩进）
import io, sys
BASE = "/workspace/3ae6a6a6d1-104a-4823-a4be-2b1f812b9633/work/quanta/"
BASE = "/workspace/3ae63754-5e9b-40bc-a26f-2a7f62e97428/work/quanta/"
F = BASE + "src/q_ops.c"; G = BASE + "src/q_optim.c"

lines = io.open(F, encoding="utf-8").read().split("\n")
PAT = "    if (dim < 0) dim += nd;"
GUARD = ['    if (dim < 0 || dim >= nd) {                 /* B73（qgate6:cross-dim8 ASan 堆越界写）：',
         '                                       *   只做了负轴归一，没有上界。ndim==8（合法上限）时',
         '                                       *   shape[8] 落在 stride[0] 上，被当作 D 使用，',
         '                                       *   于是 out->data[(o*D+d)*inner+i] 直接越界读写。 */',
         '        fprintf(stderr, "quanta[ERROR]: %s dim 越界（nd=%d）\\n", __func__, nd); return NULL; }']
out, hit = [], 0
for l in lines:
    out.append(l)
    if l == PAT:
        fn = "q?"
        # 找最近的函数签名以确定守卫可返回 NULL
        for k in range(len(out) - 2, -1, -1):
            if out[k].startswith("Var *q_") or out[k].startswith("static Var *q_"):
                fn = out[k].split("(")[0].replace("static ", "").replace("Var *", "")
                break
        out.extend(GUARD); hit += 1
print("dim 上界站点注入 =", hit)
assert hit == 13, "期望 13 处"
s = "\n".join(out)

# Muon scratch（B81）
old = "                if (sz > o->tmpcap) { o->tmp = (float *)realloc(o->tmp, (size_t)sz * sizeof(float)); o->tmpcap = sz; }"
new = ("                if (sz > o->tmpcap) {                            /* B81：realloc 失败此前既泄漏旧块、\n"
       "                     *   又把 tmpcap 抬到 sz（此后更小参数不再重试），最终把 NULL 交给正交化。 */\n"
       "                    float *nt = (float *)realloc(o->tmp, (size_t)sz * sizeof(float));\n"
       "                    if (!nt) { fprintf(stderr, \"quanta[ERROR]: Muon scratch 分配失败（sz=%d），\"\n"
       "                                       \"该参数退化为按动量直取（不做正交化）\\n\", sz);\n"
       "                    } else { o->tmp = nt; o->tmpcap = sz; }\n"
       "                    if (sz > o->tmpcap) { o->tmpcap = o->tmpcap; }")
assert s.count("float *tmp") == 0
g = io.open(G, encoding="utf-8").read()
# 结构：if (sz > o->tmpcap) { 申请 } q_muon_orthogonalize(...) ; for(...) w[j] -= lr*(o->tmp[j]+...)
old_ctx = old + "\n                q_muon_orthogonalize(&o->m[off], rows, cols, o->tmp);\n                for (int j = 0; j < sz; j++) w[j] -= lr * (o->tmp[j] + o->wd * w[j]);"
new_ctx = ("                int ns_ok = 1;\n"
           "                if (sz > o->tmpcap) {                            /* B81：realloc 失败此前既泄漏旧块、\n"
           "                     *   又把 tmpcap 抬到 sz（此后更小参数不再重试分配），最终把 NULL 交给\n"
           "                     *   正交化函数 → 空指针写。现：失败则本参数退化为普通动量步（可诊断、不崩）。 */\n"
           "                    float *nt = (float *)realloc(o->tmp, (size_t)sz * sizeof(float));\n"
           "                    if (nt) { o->tmp = nt; o->tmpcap = sz; }\n"
           "                    else { fprintf(stderr, \"quanta[ERROR]: Muon scratch 分配失败 sz=%d，该参数退化为动量步\\n\", sz); ns_ok = 0; }\n"
           "                }\n"
           "                if (ns_ok) {\n"
           "                    q_muon_orthogonalize(&o->m[off], rows, cols, o->tmp);\n"
           "                    for (int j = 0; j < sz; j++) w[j] -= lr * (o->tmp[j] + o->wd * w[j]);\n"
           "                } else {\n"
           "                    for (int j = 0; j < sz; j++) w[j] -= lr * (o->m[off + j] + o->wd * w[j]);\n"
           "                }")
assert g.count(old_ctx) == 1, "Muon 锚点未命中"
g = g.replace(old_ctx, new_ctx)
io.open(F, "w", encoding="utf-8").write(s)
io.open(G, "w", encoding="utf-8").write(g)
print("B3 写入完成")
