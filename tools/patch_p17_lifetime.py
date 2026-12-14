"""Fix bed1 P17 graph_replay's tensor lifetime mismanagement (test-bed bug, not library).
The pool/slice/cases create var_input() leaves pointing to VIEWs or temp tensors
whose underlying data is freed by tensor_free(f->x). The leaf persists in g_var_head
forever → dangling. Fix: use var_const (persistent=0) for ALL temp inputs so
var_clear_graph reclaims them; and var_free(v) the input leaf at step end.
"""
p = 'tools/qselfcheck.c'
s = open(p).read()
n = 0

def rep(a, b, tag, cnt=1):
    global s, n
    assert s.count(a) == cnt, (tag, s.count(a))
    s = s.replace(a, b)
    n += 1
    print('ok', tag)

# 1) case 5: tmk B → var_const instead of var_input
rep('''        case 5: { Tensor *B=tmk(2,(int[2]){n,k},seed+step,0.5f); y = q_add(v, var_input(B)); break; }''',
    '''        case 5: { Tensor *B=tmk(2,(int[2]){n,k},seed+step,0.5f); y = q_add(v, var_const(B)); break; }''', 'case5')

# 2) case 6: same
rep('''        case 6: { Tensor *B=tmk(1,(int[1]){k},seed+step,0.5f); y = q_mul(v, var_input(B)); f->sh[1]=k; break; }''',
    '''        case 6: { Tensor *B=tmk(1,(int[1]){k},seed+step,0.5f); y = q_mul(v, var_const(B)); f->sh[1]=k; break; }''', 'case6')

# 3) case 7: matmul B
rep('''                 Tensor *B=tmk(2,(int[2]){k,m},seed+step,0.3f);
                 y = q_matmul(v, var_input(B));''',
    '''                 Tensor *B=tmk(2,(int[2]){k,m},seed+step,0.3f);
                 y = q_matmul(v, var_const(B));''', 'case7')

# 4) case 13: maximum B
rep('''        case 13:{ Tensor *B=tmk(2,(int[2]){n,k},seed+step+3,0.4f); y = q_maximum(v, var_input(B)); break; }''',
    '''        case 13:{ Tensor *B=tmk(2,(int[2]){n,k},seed+step+3,0.4f); y = q_maximum(v, var_const(B)); break; }''', 'case13')

# 5) case 12 pool: var_input(T3) → var_const(T3) so view is reclaimed by graph
rep('''                 y = q_max_pool1d(var_input(T3), kern, str);''',
    '''                 y = q_max_pool1d(var_const(T3), kern, str);''', 'case12')

# 6) case 9/14 etc — same principle: var_input → var_const for temp tensors.
#    All `var_input(f->x)` at top of apply_step becomes the STEP-LOCAL leaf (persistent=1,
#    freed by var_free at bottom). Temp B tensors become var_const.

# 7) At the END of apply_step, replace the copy/tensor_free/var_clear_graph block
#    to free the input leaf properly.
rep('''    if (!y) return 0;
    double worst_rel = 0; (void)worst_rel;
    /* 把结果复制成新的独立张量（切断与图节点的共享），图随后销毁 */
    Tensor *copy = tensor_create(y->data->ndim > 2 ? 2 : 2,
                                 (int[2]){ f->sh[0], f->sh[1] });
    if (copy && copy->size == y->data->size) memcpy(copy->data, y->data->data, sizeof(float)*(size_t)copy->size);
    if (copy) {
        /* f->x 旧拥有者的释放交给 var_free(v)... 我们每步把叶子当 persistent 处理：
         * var_input 的叶子 persistent=1，clear_graph 不释放它，需要显式释放 */
        Tensor *old = f->x;
        var_clear_graph(y);
        if (old) tensor_free(old);
        f->x = copy;
    } else { var_clear_graph(y); return 0; }
    return 1;''',
'''    if (!y) return 0;
    /* v8 修复（夜间发现 H16：heap corruption in P17 test-bed lifecycle）：
     * 1) 输入叶子 v（var_input(f->x)）是 persistent=1，var_clear_graph 不释放 →
     *    累积在 g_var_head 里，数据可能被 tensor_free → 悬空。
     *    修复：step 结束时 var_free(v) 从链表摘除（不释放 f->x 数据——那是
     *    tensor_free 的事），并把所有临时 B 用 var_const 让 clear_graph 回收。
     * 2) 池化 case 的 T3 是 tensor_reshape 视图（owns=0）：var_input(T3) 叶子
     *    引用了一个即将随 tensor_free(old) 消失的数据指针 → 悬空。
     *    修复：改 var_const(T3)（persistent=0），clear_graph 回收视图结构但不释放数据。 */
    Tensor *copy = tensor_create(2, (int[2]){ f->sh[0], f->sh[1] });
    if (copy && copy->size == y->data->size) {
        memcpy(copy->data, y->data->data, sizeof(float)*(size_t)copy->size);
    }
    if (copy) {
        var_clear_graph(y);        /* 释放所有中间节点 + var_const 的临时（含 T3 视图/B） */
        var_free(v);              /* 摘除本 step 的 persistent 输入叶子（数据由 tensor_free 管） */
        Tensor *old = f->x;
        if (old) tensor_free(old);
        f->x = copy;
    } else {
        var_clear_graph(y);
        var_free(v);
        return 0;
    }
    return 1;''', 'tail-fix')

open(p, 'w').write(s)
print('P17 lifecycle fixed', n, 'edits')
