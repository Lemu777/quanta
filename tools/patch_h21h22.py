#!/usr/bin/env python3
# H21: OP_GROUPNORM backward — v7 pair->slot 静态映射存在 (n,grp) 撞槽并发 += 与
#      求和顺序随线程数抖动；改为「n 连续块私有槽 + 定序归并」（H20/H18 同族手法）。
# H22: OP_KAN backward — 同款缺陷（pair(n,o) 撞槽 → wg[kk] 并发 +=）。
F = "/workspace/3ae63754-5e9b-40bc-a26f-2a7f62e97428/work/quanta/src/q_ops.c"
src = open(F, encoding="utf-8").read()

# ---------------- H21 group_norm ----------------
old_gn = '''            /* v7：gamma/beta 跨样本共享 —— 原用 `omp atomic` 浮点累加，
             * 相加顺序随线程抢占抖动 ⇒ 同配置两次反向可不逐位相等。
             * 改为「(n,grp) 对定序映射进私有槽 + 槽号升序定长归并」。 */
            const int gn_pairs = N * G;
            DetAcc gnd = det_acc_begin((long)C * 2, gn_pairs);
            const int gnd_ok = (gnd.buf != NULL);
            float *gn_g = gnd_ok ? NULL : gamma->grad->data;
            float *gn_b = gnd_ok ? NULL : beta->grad->data;
            #pragma omp parallel for schedule(static) collapse(2)
            for (int n = 0; n < N; n++) {
                for (int grp = 0; grp < G; grp++) {
                    float *sl_g, *sl_b;
                    if (gnd_ok) {
                        int pair_id = n * G + grp;
                        int sb = (int)((long)pair_id * gnd.nslots / gn_pairs);
                        if (sb >= gnd.nslots) sb = gnd.nslots - 1;
                        sl_g = gnd.buf + (size_t)sb * (size_t)C * 2;
                    } else sl_g = gn_g;
                    sl_b = gnd_ok ? (sl_g + C) : gn_b;'''
new_gn = '''            /* H21：v7 的「(n,grp) 按 pair_id 静态除映射进 nslots 槽 + collapse(2)」有缺陷——
             * 同一 grp、不同 n 的两个 pair 可以落进同一槽，对 sl_g[grp*Cg+ci]/sl_b[...] 并发
             * 非原子 +=（数据竞争）；且 nslots=omp_get_max_threads() 使求和顺序随线程数变化
             * （实测同版本 quanta：T=1 与 T≥2 的 gamma/beta 梯度在 ULP 级分叉）。
             * 修复（H20 手法）：并行域=n 连续区间 blk（槽数只由 N 与 gn_thr 决定，与运行时
             * 线程调度无关），块内按 (n,grp,ci) 固定序串行累加进块私有槽，
             * 块间严格按 blk 升序定长归并；dX 下标含 n ⇒ 每个元素只被唯一块触碰（直写）。 */
            int gn_thr = 1;
#ifdef _OPENMP
            gn_thr = q_num_light_threads();
            if (gn_thr > N) gn_thr = N;
            if (gn_thr < 1) gn_thr = 1;
#endif
            float *gn_part = (float *)calloc((size_t)gn_thr * (size_t)C * 2, sizeof(float));
            #pragma omp parallel for schedule(static, 1) num_threads(gn_thr)
            for (int blk = 0; blk < gn_thr; blk++) {
              int lo = (int)((long long)N * blk / gn_thr);
              int hi = (int)((long long)N * (blk + 1) / gn_thr);
              float *sl_g, *sl_b;
              if (gn_part) { sl_g = gn_part + (size_t)blk * (size_t)C * 2; sl_b = sl_g + C; }
              else { sl_g = gamma->grad->data; sl_b = beta->grad->data; }   /* OOM：串行直写回退 */
              for (int n = lo; n < hi; n++) {
                for (int grp = 0; grp < G; grp++) {'''
assert src.count(old_gn) == 1, f"gncount {src.count(old_gn)}"
src = src.replace(old_gn, new_gn)

old_gn2 = '''                        sl_g[grp * Cg + ci] += dgamma;   /* v7：私有槽，非 atomic */
                        sl_b[grp * Cg + ci] += dbeta;'''
new_gn2 = '''                        sl_g[grp * Cg + ci] += dgamma;   /* 块私有槽，块内串行（非 atomic） */
                        sl_b[grp * Cg + ci] += dbeta;'''
assert src.count(old_gn2) == 1
src = src.replace(old_gn2, new_gn2)

old_gn3 = '''                    }
                }
            }
            if (gnd_ok) {
                for (int sb = 0; sb < gnd.nslots; sb++) {           /* gamma 段 */
                    const float *q = gnd.buf + (size_t)sb * (size_t)C * 2;
                    for (int i = 0; i < C; i++) gamma->grad->data[i] += q[i];
                }
                for (int sb = 0; sb < gnd.nslots; sb++) {           /* beta 段，同序 */
                    const float *q = gnd.buf + (size_t)sb * (size_t)C * 2 + C;
                    for (int i = 0; i < C; i++) beta->grad->data[i] += q[i];
                }
            }
            det_acc_end(&gnd);
            break;
        }
        case OP_MAXPOOL1D: {'''
new_gn3 = '''                    }
                }
              }
            }
            if (gn_part) {                                           /* blk 升序定长归并 */
                for (int sb = 0; sb < gn_thr; sb++) {               /* gamma 段 */
                    const float *q = gn_part + (size_t)sb * (size_t)C * 2;
                    for (int i = 0; i < C; i++) gamma->grad->data[i] += q[i];
                }
                for (int sb = 0; sb < gn_thr; sb++) {               /* beta 段，同序 */
                    const float *q = gn_part + (size_t)sb * (size_t)C * 2 + C;
                    for (int i = 0; i < C; i++) beta->grad->data[i] += q[i];
                }
                free(gn_part);
            }
            break;
        }
        case OP_MAXPOOL1D: {'''
assert src.count(old_gn3) == 1, f"gn3 {src.count(old_gn3)}"
src = src.replace(old_gn3, new_gn3)

# ---------------- H22 kan ----------------
old_kan = '''            /* v7：W->grad 跨样本共享 —— 私有槽 + 定序归并（取代非确定的 atomic 浮点累加）。
             * X->grad 每样本独立，仍直写。 */
            const int kan_pairs = N * out;
            const long kan_wsz = (long)out * in * nb;
            DetAcc kand = det_acc_begin(kan_wsz, kan_pairs);
            const int kan_ok = (kand.buf != NULL);
            float *kan_sink = kan_ok ? NULL : Wd;
            #pragma omp parallel for schedule(static) collapse(2)
            for (int n = 0; n < N; n++)
                for (int o = 0; o < out; o++) {
                    float *Wg;
                    if (kan_ok) {
                        int pair_id = n * out + o;
                        int sb = (int)((long)pair_id * kand.nslots / kan_pairs);
                        if (sb >= kand.nslots) sb = kand.nslots - 1;
                        Wg = kand.buf + (size_t)sb * (size_t)kan_wsz;
                    } else Wg = kan_sink;'''
new_kan = '''            /* H22（H21 同族）：pair(n,o) 静态除映射同样可撞槽 —— 同 o 不同 n 的
             * 两个 pair 落进同一槽时对 wg[kk] 并发 +=；求和顺序亦随线程数变。 */
            const long kan_wsz = (long)out * in * nb;
            int kan_thr = 1;
#ifdef _OPENMP
            kan_thr = q_num_light_threads();
            if (kan_thr > N) kan_thr = N;
            if (kan_thr < 1) kan_thr = 1;
#endif
            float *kan_part = (float *)calloc((size_t)kan_thr * (size_t)kan_wsz, sizeof(float));
            #pragma omp parallel for schedule(static, 1) num_threads(kan_thr)
            for (int blk = 0; blk < kan_thr; blk++) {
              int lo = (int)((long long)N * blk / kan_thr);
              int hi = (int)((long long)N * (blk + 1) / kan_thr);
              for (int n = lo; n < hi; n++)
                for (int o = 0; o < out; o++) {
                    float *Wg = kan_part ? kan_part + (size_t)blk * (size_t)kan_wsz
                                         : Wd;   /* OOM：串行直写回退（单块） */'''
assert src.count(old_kan) == 1, f"kan {src.count(old_kan)}"
src = src.replace(old_kan, new_kan)

old_kan2 = '''                        Xd[n * in + i] += gl * dx;
                    }
                }
            if (kan_ok) det_acc_merge(&kand, Wd, kan_wsz);
            det_acc_end(&kand);
            break;'''
new_kan2 = '''                        Xd[n * in + i] += gl * dx;
                    }
                }
            }
            if (kan_part) {                                   /* blk 升序定长归并 */
                for (int sb = 0; sb < kan_thr; sb++) {
                    const float *q = kan_part + (size_t)sb * (size_t)kan_wsz;
                    for (long i2 = 0; i2 < kan_wsz; i2++) Wd[i2] += q[i2];
                }
                free(kan_part);
            }
            break;'''
assert src.count(old_kan2) == 1, f"kan2 {src.count(old_kan2)}"
src = src.replace(old_kan2, new_kan2)

open(F, "w", encoding="utf-8").write(src)
print("H21/H22 patches applied")
