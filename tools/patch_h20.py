#!/usr/bin/env python3
# H20: fix OP_CONV2D backward block (pre-existing numerical bug in handoff v8.2.0-opt)
import sys
F = "/workspace/3ae63754-5e9b-40bc-a26f-2a7f62e97428/work/quanta/src/q_ops.c"
src = open(F, encoding="utf-8").read()
old = '''        case OP_CONV2D: {
            Conv2DCtx *c = (Conv2DCtx *)v->ctx;
            int N = g->shape[0], Cin = c->in_ch, Cout = c->out_ch, kH = c->kH, kW = c->kW;
            int H = c->H, Wd = c->W, Hh = H - kH + 1, Ww = Wd - kW + 1;
            int has_b2 = (v->nprev >= 3) && v->prev[2];
            ensure_grad(v->prev[0]); ensure_grad(v->prev[1]);
            if (has_b2) ensure_grad(v->prev[2]);
            Tensor *dW = tensor_zeros(4, (int[4]){Cout, Cin, kH, kW});
            Tensor *db = has_b2 ? tensor_zeros(1, (int[1]){Cout}) : NULL;
            Tensor *dA = tensor_zeros(4, (int[4]){N, Cin, H, Wd});
            /* v7 确定性重写（同 CONV1D）：
             *   原实现「collapse(2) + 三处 omp atomic float 累加」→ 求和顺序随调度抖动，
             *   梯度不可复现；且每个命中一次 atomic，性能也差。
             *   改为：把 (n, oc) 对按固定顺序分配进 nb 个私有槽，槽内串行累加，
             *   槽间按槽号升序定长归并。dA 因 (n,oc) 分槽后其 [n,:,:] 切片天然独立。*/
            long npairs = (long)N * Cout;
            DetAcc c2 = det_acc_begin((long)Cout * Cin * kH * kW + Cout, (int)npairs);
            const int c2_ok = (c2.buf != NULL);
            const long wstride = (long)Cout * Cin * kH * kW + Cout;
            const int Wn = Cout * Cin * kH * kW;
            const float *gd = g->data;
            const int gs0 = g->stride[0], gs1 = g->stride[1], gs2 = g->stride[2], gs3 = g->stride[3];
            const float *Ad = v->prev[0]->data->data;
            const float *Wd_ = v->prev[1]->data->data;
            const int ws0 = v->prev[1]->data->stride[0], ws1 = v->prev[1]->data->stride[1];
            const int ws2 = v->prev[1]->data->stride[2], ws3 = v->prev[1]->data->stride[3];
            const int dA0 = dA->stride[0], dA1 = dA->stride[1], dA2 = dA->stride[2], dA3 = dA->stride[3];
            float *pw_sink = c2_ok ? NULL : dW->data;
            #pragma omp parallel for schedule(static) collapse(2)
            for (int n = 0; n < N; n++)
                for (int oc = 0; oc < Cout; oc++) {
                    float *slot;
                    if (c2_ok) {
                        int pair_id = (int)((long)n * Cout + oc);
                        int b = (int)((long)pair_id * c2.nslots / npairs);
                        if (b >= c2.nslots) b = c2.nslots - 1;
                        slot = c2.buf + (size_t)b * (size_t)wstride;
                    } else slot = pw_sink;              /* 退化：串行归并前的槽数=1 */
                    float *pw = slot, *pb = slot + Wn;
                    for (int hh = 0; hh < Hh; hh++)
                        for (int ww = 0; ww < Ww; ww++) {
                            float go = gd[n * gs0 + oc * gs1 + hh * gs2 + ww * gs3];
                            for (int ic = 0; ic < Cin; ic++)
                                for (int kh = 0; kh < kH; kh++)
                                    for (int kw = 0; kw < kW; kw++) {
                                        int ai = n * dA0 + ic * dA1 + (hh + kh) * dA2 + (ww + kw) * dA3;
                                        int wi = oc * ws0 + ic * ws1 + kh * ws2 + kw * ws3;
                                        pw[wi] += Ad[ai] * go;
                                        dA->data[ai] += Wd_[wi] * go;
                                    }
                            if (pb) pb[oc] += go;
                        }
                }
            if (c2_ok) {
                /* 定长归并：先把私有槽按槽号升序加回 dW/db */
                for (int b = 0; b < c2.nslots; b++) {
                    float *slot = c2.buf + (size_t)b * (size_t)wstride;
                    for (int i = 0; i < Wn; i++) dW->data[i] += slot[i];
                    if (db) for (int i = 0; i < Cout; i++) db->data[i] += slot[Wn + i];
                }
            }
            det_acc_end(&c2);
            tensor_add_inplace(v->prev[1]->grad, dW);
            if (has_b2) tensor_add_inplace(v->prev[2]->grad, db);
            tensor_add_inplace(v->prev[0]->grad, dA);
            tensor_free(dW); if (db) tensor_free(db); tensor_free(dA);
            break;
        }
'''
new = '''        case OP_CONV2D: {
            Conv2DCtx *c = (Conv2DCtx *)v->ctx;
            int N = g->shape[0], Cin = c->in_ch, Cout = c->out_ch, kH = c->kH, kW = c->kW;
            int H = c->H, Wd_ = c->W, Hh = H - kH + 1, Ww = Wd_ - kW + 1;
            int has_b2 = (v->nprev >= 3) && v->prev[2];
            ensure_grad(v->prev[0]); ensure_grad(v->prev[1]);
            if (has_b2) ensure_grad(v->prev[2]);
            Tensor *dW = tensor_zeros(4, (int[4]){Cout, Cin, kH, kW});
            Tensor *db = has_b2 ? tensor_zeros(1, (int[1]){Cout}) : NULL;
            Tensor *dA = tensor_zeros(4, (int[4]){N, Cin, H, Wd_});
            const float *Wv = v->prev[1]->data->data;           /* W 数据 */
            /* H20 修复交接版 conv2d(valid) 反传的 3 个正确性问题（v8.2.0-opt 遗留数值 bug）：
             *   (a) 数据竞争：collapse(2) 的 (n, oc) 对按静态除映射进 nslots 私有槽，
             *       两个不同线程的 pair 可以命中**同一槽**，对同一 pw[wi]/db/pb 做
             *       非原子 float +=；dA->data[ai] 亦同。结果随调度时序抖动。
             *   (b) 求和顺序随线程数变化：槽数 = det_acc_begin 的 omp_get_max_threads()，
             *       即使单进程内同 seed 也会因线程数不同得到不同梯度（违反「梯度可复现」契约）。
             *   (c) 读下标用来源张量自身 stride、写下标用规范 stride 的分离：
             *       旧码用 `Ad[ai]`，ai 又作 dA 下标；`wi` 又当 `Wd_` 又当 `pw` 槽下标。
             *       若输入切片/转置产生非连续 stride 的 A（当前创建路径不会，但 latent），读错。 */
            /* 新实现 = Conv1D 已验证范式：
             *   - 并行域 blk（连续 n 区间），块数 nthr = min(轻线程数, N)；线程调度不改变块界；
             *   - pw/pb 每块私有槽（槽数与线程数**无关**=只与块数=与 N/nthr 公式有关），
             *     按 blk 升序定长串行归并 → 求和顺序可复现；
             *   - dA 每个元素仅被唯一 blk 写 → **独占直写共享数组**，无需私有副本、无竞争；
             *   - 读 Ad/Wv 永远用 A/W 的 stride；wslot 用 dW 规范下标（与 conv 前向同构）。 */
            int nthr = 1;
#ifdef _OPENMP
            nthr = q_num_light_threads();
            if (nthr > N) nthr = N;
            if (nthr < 1) nthr = 1;
#endif
            const int Wn = Cout * Cin * kH * kW;
            const long slotstride = (long)Wn + Cout;
            float *part = (float *)calloc((size_t)nthr * (size_t)slotstride, sizeof(float));
            const float *gd = g->data;
            const int gs0 = g->stride[0], gs1 = g->stride[1], gs2 = g->stride[2], gs3 = g->stride[3];
            const float *Ad = v->prev[0]->data->data;
            const int as0 = v->prev[0]->data->stride[0], as1 = v->prev[0]->data->stride[1];
            const int as2 = v->prev[0]->data->stride[2], as3 = v->prev[0]->data->stride[3];
            const int ws0 = v->prev[1]->data->stride[0], ws1 = v->prev[1]->data->stride[1];
            const int ws2 = v->prev[1]->data->stride[2], ws3 = v->prev[1]->data->stride[3];
            const int da0 = dA->stride[0], da1 = dA->stride[1], da2 = dA->stride[2], da3 = dA->stride[3];
            #pragma omp parallel for schedule(static, 1) num_threads(nthr)
            for (int blk = 0; blk < nthr; blk++) {
                int lo = (int)((long long)N * blk / nthr);
                int hi = (int)((long long)N * (blk + 1) / nthr);
                float *pw, *pb;
                if (part) { pw = part + (size_t)blk * (size_t)slotstride; pb = pw + Wn; }
                else      { pw = dW->data; pb = db ? db->data : NULL; }   /* OOM：串行回退 */
                for (int n = lo; n < hi; n++)
                    for (int oc = 0; oc < Cout; oc++) {
                        float dbacc = 0.0f;
                        for (int hh = 0; hh < Hh; hh++)
                            for (int ww = 0; ww < Ww; ww++) {
                                float go = gd[n * gs0 + oc * gs1 + hh * gs2 + ww * gs3];
                                for (int ic = 0; ic < Cin; ic++)
                                    for (int kh = 0; kh < kH; kh++)
                                        for (int kw = 0; kw < kW; kw++) {
                                            int ai_r = n * as0 + ic * as1 + (hh + kh) * as2 + (ww + kw) * as3;
                                            int ai_w = n * da0 + ic * da1 + (hh + kh) * da2 + (ww + kw) * da3;
                                            int wread = oc * ws0 + ic * ws1 + kh * ws2 + kw * ws3;
                                            int wslot = ((oc * Cin + ic) * kH + kh) * kW + kw;
                                            pw[wslot] += Ad[ai_r] * go;
                                            dA->data[ai_w] += Wv[wread] * go;
                                        }
                                dbacc += go;
                            }
                        if (pb) pb[oc] += dbacc;
                    }
            }
            if (part) {
                for (int blk = 0; blk < nthr; blk++) {           /* 严格 blk 升序定长归并 */
                    const float *pw = part + (size_t)blk * (size_t)slotstride;
                    const float *pb = pw + Wn;
                    for (int i = 0; i < Wn; i++) dW->data[i] += pw[i];
                    if (db) for (int i = 0; i < Cout; i++) db->data[i] += pb[i];
                }
                free(part);
            }
            tensor_add_inplace(v->prev[1]->grad, dW);
            if (has_b2) tensor_add_inplace(v->prev[2]->grad, db);
            tensor_add_inplace(v->prev[0]->grad, dA);
            tensor_free(dW); if (db) tensor_free(db); tensor_free(dA);
            break;
        }
'''
assert src.count(old) == 1, f"old count={src.count(old)}"
src = src.replace(old, new)
open(F, "w", encoding="utf-8").write(src)
print("H20 patch written OK")
