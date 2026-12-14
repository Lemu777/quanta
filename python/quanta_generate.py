"""quanta_generate.py —— quanta CPU 自回归生成引擎的 Python ctypes 封装（零额外依赖）

让 Python 侧也能驱动 quanta 的 KV-cache Transformer 生成引擎：
  - 创建解码器模型（Xavier 初始化）
  - KV-cache 单步解码（gen_step）/ 全序列前向（gen_forward_full，用于对拍）
  - 贪心解码（gen_generate）

纯 ctypes 封装，不依赖 numpy；x / logits 以 Python list[float] 交互。

示例：
    g = QuantaGenerate().new_model(D=64, H=4, dff=128, nl=4, vocab=128)
    g.new_kvcache(B=1, cap=256)
    g.reset()
    logits = g.step(prompt_token_embedding, pos=0)   # [B*vocab]
    out = g.generate(prompt, next_emb, max_new=8)    # [B*max_new]
"""
import ctypes
import os

_DEFAULT_LIB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "libquanta.so")


class QuantaGenerate:
    def __init__(self, libpath=None):
        lib = libpath or _DEFAULT_LIB
        if not os.path.exists(lib):
            raise FileNotFoundError("libquanta.so 未找到，请先 `make lib`：%s" % lib)
        self.lib = ctypes.CDLL(os.path.abspath(lib))
        self._proto()
        self.m = None
        self.cache_ptrs = []
        self.D = self.H = self.dff = self.nl = self.vocab = 0

    def _proto(self):
        L = self.lib
        L.gen_model_new.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                    ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_uint]
        L.gen_model_new.restype = ctypes.c_void_p
        L.gen_model_free.argtypes = [ctypes.c_void_p]
        L.gen_kvcache_new.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
        L.gen_kvcache_new.restype = ctypes.c_void_p
        L.gen_kvcache_reset.argtypes = [ctypes.c_void_p]
        L.gen_kvcache_free.argtypes = [ctypes.c_void_p]
        L.gen_step.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p),
                               ctypes.c_int, ctypes.POINTER(ctypes.c_float),
                               ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_float)]
        L.gen_step.restype = ctypes.c_int
        L.gen_forward_full.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float),
                                       ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_float)]
        L.gen_generate.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p),
                                   ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                   ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
                                   ctypes.POINTER(ctypes.c_int), ctypes.c_float]
        L.gen_generate.restype = ctypes.c_int
        # int8 推理路径
        L.gen_model_quantize_int8.argtypes = [ctypes.c_void_p]
        L.gen_step_int8.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p),
                                    ctypes.c_int, ctypes.POINTER(ctypes.c_float),
                                    ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_float)]
        L.gen_step_int8.restype = ctypes.c_int
        L.gen_forward_full_int8.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float),
                                            ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_float)]
        L.gen_generate_int8.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p),
                                        ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
                                        ctypes.POINTER(ctypes.c_int), ctypes.c_float]
        L.gen_generate_int8.restype = ctypes.c_int
        # R91 mmap 权重加载
        L.gen_model_save.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        L.gen_model_save.restype = ctypes.c_int
        L.gen_model_load_mmap.argtypes = [ctypes.c_char_p]
        L.gen_model_load_mmap.restype = ctypes.c_void_p
        L.gen_model_get_dims.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int),
                                         ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
                                         ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
                                         ctypes.POINTER(ctypes.c_float)]
        L.gen_model_get_dims.restype = None
        # R92 int8 KV-cache
        L.gen_kvcache_new_int8.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
        L.gen_kvcache_new_int8.restype = ctypes.c_void_p

    def new_model(self, D, H, dff, nl, vocab, base=10000.0, seed=12345):
        self.D, self.H, self.dff, self.nl, self.vocab = D, H, dff, nl, vocab
        self.m = self.lib.gen_model_new(D, H, dff, nl, vocab, ctypes.c_float(base), ctypes.c_uint(seed))
        if not self.m:
            raise RuntimeError("gen_model_new 失败（参数非法？）")
        return self

    def new_kvcache(self, B, cap, int8=False):
        """创建 n_layers 个 KV-cache。int8=True 时用 int8 量化存储（R92，长上下文显存再降 ~4×）。"""
        if not self.m:
            raise RuntimeError("请先 new_model")
        d = self.D // self.H
        self.cache_ptrs = []
        fn = self.lib.gen_kvcache_new_int8 if int8 else self.lib.gen_kvcache_new
        for _ in range(self.nl):
            p = fn(B, self.H, d, cap)
            if not p:
                raise RuntimeError("gen_kvcache_new%s 失败" % ("_int8" if int8 else ""))
            self.cache_ptrs.append(p)
        self._B = B
        self._cap = cap
        self._int8_kv = int8
        return self

    def reset(self):
        for p in self.cache_ptrs:
            self.lib.gen_kvcache_reset(p)

    def _caches_arg(self):
        arr = (ctypes.c_void_p * len(self.cache_ptrs))(*self.cache_ptrs)
        return arr

    def step(self, x, pos):
        """单步自回归。x: list[float] 长度 B*D；返回 logits: list[float] 长度 B*vocab。"""
        B, D = self._B, self.D
        xbuf = (ctypes.c_float * (B * D))(*[float(v) for v in x])
        lbuf = (ctypes.c_float * (B * self.vocab))()
        rc = self.lib.gen_step(self.m, self._caches_arg(), self.nl, xbuf, B, pos, lbuf)
        if rc != 0:
            raise RuntimeError("gen_step 失败 rc=%d（可能为 cache 容量不足）" % rc)
        return [lbuf[i] for i in range(B * self.vocab)]

    def forward_full(self, x, T):
        """全序列前向（无缓存 + 因果掩码）。x: list[float] 长度 B*T*D；返回 logits 长度 B*T*vocab。"""
        B, D = self._B, self.D
        xbuf = (ctypes.c_float * (B * T * D))(*[float(v) for v in x])
        lbuf = (ctypes.c_float * (B * T * self.vocab))()
        self.lib.gen_forward_full(self.m, xbuf, B, T, lbuf)
        return [lbuf[i] for i in range(B * T * self.vocab)]

    def generate(self, prompt, next_emb, max_new, temp=0.0):
        """贪心解码（fp32）。prompt: list[float] 长度 B*P*D；next_emb: list[float] 长度 B*max_new*D；
        返回 out: list[int] 长度 B*max_new。"""
        B, D = self._B, self.D
        P = len(prompt) // (B * D)
        pbuf = (ctypes.c_float * (B * P * D))(*[float(v) for v in prompt])
        nbuf = (ctypes.c_float * (B * max_new * D))(*[float(v) for v in next_emb])
        obuf = (ctypes.c_int * (B * max_new))()
        rc = self.lib.gen_generate(self.m, self._caches_arg(), B, P, max_new, pbuf, nbuf, obuf, ctypes.c_float(temp))
        if rc != 0:
            raise RuntimeError("gen_generate 失败 rc=%d" % rc)
        return [obuf[i] for i in range(B * max_new)]

    # ---------------- int8 推理路径 ----------------
    def quantize_int8(self):
        """把当前模型权重预量化为 int8（幂等）。需在 step_int8/forward_full_int8 前调用。"""
        if not self.m:
            raise RuntimeError("请先 new_model")
        self.lib.gen_model_quantize_int8(self.m)
        return self

    def step_int8(self, x, pos):
        """单步自回归（int8）。x: list[float] 长度 B*D；返回 logits: list[float] 长度 B*vocab。"""
        B, D = self._B, self.D
        xbuf = (ctypes.c_float * (B * D))(*[float(v) for v in x])
        lbuf = (ctypes.c_float * (B * self.vocab))()
        rc = self.lib.gen_step_int8(self.m, self._caches_arg(), self.nl, xbuf, B, pos, lbuf)
        if rc != 0:
            raise RuntimeError("gen_step_int8 失败 rc=%d（需先 quantize_int8；可能为 cache 容量不足）" % rc)
        return [lbuf[i] for i in range(B * self.vocab)]

    def forward_full_int8(self, x, T):
        """全序列前向（int8）。x: list[float] 长度 B*T*D；返回 logits 长度 B*T*vocab。"""
        B, D = self._B, self.D
        xbuf = (ctypes.c_float * (B * T * D))(*[float(v) for v in x])
        lbuf = (ctypes.c_float * (B * T * self.vocab))()
        self.lib.gen_forward_full_int8(self.m, xbuf, B, T, lbuf)
        return [lbuf[i] for i in range(B * T * self.vocab)]

    def generate_int8(self, prompt, next_emb, max_new, temp=0.0):
        """贪心解码（int8）。返回 out: list[int] 长度 B*max_new。"""
        B, D = self._B, self.D
        P = len(prompt) // (B * D)
        pbuf = (ctypes.c_float * (B * P * D))(*[float(v) for v in prompt])
        nbuf = (ctypes.c_float * (B * max_new * D))(*[float(v) for v in next_emb])
        obuf = (ctypes.c_int * (B * max_new))()
        rc = self.lib.gen_generate_int8(self.m, self._caches_arg(), B, P, max_new, pbuf, nbuf, obuf, ctypes.c_float(temp))
        if rc != 0:
            raise RuntimeError("gen_generate_int8 失败 rc=%d" % rc)
        return [obuf[i] for i in range(B * max_new)]

    def set_prompt_len(self, P):
        self._P = P

    # ---------------- R91: mmap 权重加载 ----------------
    def save_model(self, path):
        """把当前模型权重（fp32，及已量化时的 int8/scale）序列化到二进制文件。"""
        if not self.m:
            raise RuntimeError("请先 new_model")
        b = path.encode() if isinstance(path, str) else path
        rc = self.lib.gen_model_save(self.m, b)
        if rc != 0:
            raise RuntimeError("gen_model_save 失败 rc=%d" % rc)
        return self

    def load_model_mmap(self, path):
        """零拷贝 mmap 载入权重文件，返回 self（维度自动从文件读取）。
        若此前已有模型会先释放旧模型。"""
        if self.m:
            self.free()
        b = path.encode() if isinstance(path, str) else path
        m = self.lib.gen_model_load_mmap(b)
        if not m:
            raise RuntimeError("gen_model_load_mmap 失败（文件不存在/损坏/维度非法）")
        self.m = m
        D = ctypes.c_int(); H = ctypes.c_int(); dff = ctypes.c_int()
        nl = ctypes.c_int(); vocab = ctypes.c_int(); base = ctypes.c_float()
        self.lib.gen_model_get_dims(m, ctypes.byref(D), ctypes.byref(H), ctypes.byref(dff),
                                    ctypes.byref(nl), ctypes.byref(vocab), ctypes.byref(base))
        self.D, self.H, self.dff, self.nl, self.vocab = D.value, H.value, dff.value, nl.value, vocab.value
        return self

    def free(self):
        for p in self.cache_ptrs:
            self.lib.gen_kvcache_free(p)
        self.cache_ptrs = []
        if self.m:
            self.lib.gen_model_free(self.m)
            self.m = None

    def __del__(self):
        try:
            self.free()
        except Exception:
            pass


if __name__ == "__main__":
    # 自测：Python 侧复现「KV-cache 逐步解码 ≡ 全序列前向」金标准
    import random
    D, H, dff, nl, vocab, B, P = 64, 4, 128, 4, 128, 1, 16
    g = QuantaGenerate().new_model(D, H, dff, nl, vocab)
    g.new_kvcache(B, P + 64)
    g.set_prompt_len(P)

    rnd = random.Random(777)
    prompt = [rnd.uniform(-1, 1) for _ in range(B * P * D)]
    lfull = g.forward_full(prompt, P)

    g.reset()
    lstep = []
    xt = [0.0] * (B * D)
    maxdiff = 0.0
    for p in range(P):
        for b in range(B):
            for j in range(D):
                xt[b * D + j] = prompt[(b * P + p) * D + j]
        lg = g.step(xt, p)
        for b in range(B):
            for v in range(vocab):
                a = lfull[(b * P + p) * vocab + v]
                bv = lg[b * vocab + v]
                d = abs(a - bv)
                if d > maxdiff:
                    maxdiff = d
    print("  [Python] KV-cache vs 全序列前向 max|Δlogits| = %.3e" % maxdiff)
    print("  [Python] 一致性 %s" % ("PASS" if maxdiff < 1e-2 else "FAIL"))

    # int8 路径自测：int8 全序列 ≈ fp32 全序列；int8 step ≡ int8 full
    g.quantize_int8()
    lfull_i = g.forward_full_int8(prompt, P)
    rel = max(abs(a - b) for a, b in zip(lfull, lfull_i)) / (max(abs(a) for a in lfull) + 1e-9)
    print("  [Python] int8 全序列 vs fp32 全序列 整体相对误差 = %.4f" % rel)
    print("  [Python] int8 近似 fp32 %s" % ("PASS" if rel < 0.1 else "FAIL"))

    g.reset()
    lstep_i = []
    maxdiff_i = 0.0
    for p in range(P):
        for b in range(B):
            for j in range(D):
                xt[b * D + j] = prompt[(b * P + p) * D + j]
        lg = g.step_int8(xt, p)
        for b in range(B):
            for v in range(vocab):
                a = lfull_i[(b * P + p) * vocab + v]
                bv = lg[b * vocab + v]
                d = abs(a - bv)
                if d > maxdiff_i:
                    maxdiff_i = d
    print("  [Python] int8 KV-cache vs int8 全序列 max|Δlogits| = %.3e" % maxdiff_i)
    print("  [Python] int8 一致性 %s" % ("PASS" if maxdiff_i < 1e-2 else "FAIL"))

    # R91 mmap 权重加载自测：save（含 int8）→ load_mmap → 前向逐位一致
    import os as _os
    tmppath = "/tmp/quanta_gen_py_int8.bin"
    g.save_model(tmppath)
    g2 = QuantaGenerate().load_model_mmap(tmppath)
    g2.new_kvcache(B, P + 64)
    g2.set_prompt_len(P)
    lfull_mm = g2.forward_full(prompt, P)
    d_mm = max(abs(a - b) for a, b in zip(lfull, lfull_mm))
    print("  [Python mmap] fp32 full vs 原 max|Δ| = %.3e" % d_mm)
    print("  [Python mmap] %s" % ("PASS" if d_mm < 1e-2 else "FAIL"))
    lfull_mm_i = g2.forward_full_int8(prompt, P)
    d_mm_i = max(abs(a - b) for a, b in zip(lfull_i, lfull_mm_i))
    print("  [Python mmap] int8 full vs 原 max|Δ| = %.3e" % d_mm_i)
    print("  [Python mmap-int8] %s" % ("PASS" if d_mm_i < 1e-2 else "FAIL"))
    g2.free()
    try: _os.remove(tmppath)
    except OSError: pass
    g.free()

    # R92 int8 KV-cache 自测：fp32-KV 与 int8-KV 逐步解码接近 + 生成确定性
    g_fp = QuantaGenerate().new_model(D, H, dff, nl, vocab, 10000.0, 12345).quantize_int8()
    g_i8 = QuantaGenerate().new_model(D, H, dff, nl, vocab, 10000.0, 12345).quantize_int8()
    g_fp.new_kvcache(B, P + 64, int8=False)
    g_i8.new_kvcache(B, P + 64, int8=True)
    log_fp = None
    for t in range(P):
        x = prompt[t * D:(t + 1) * D]
        log_fp = g_fp.step_int8(x, t)
        log_i8 = g_i8.step_int8(x, t)
    d_kv = max(abs(a - b) for a, b in zip(log_fp, log_i8))
    print("  [Python int8-KV] vs fp32-KV logits max|Δ| = %.3e" % d_kv)
    print("  [Python int8-KV] %s" % ("PASS" if d_kv < 0.5 else "FAIL"))
    # 生成确定性：int8-KV 两次一致
    next_emb = [((i * 0.13 + 0.2) % 1.0) * 2 - 1 for i in range(B * 12 * D)]
    g_i8.new_kvcache(B, P + 64, int8=True)
    o1 = g_i8.generate_int8(prompt, next_emb, 12)
    g_i8.new_kvcache(B, P + 64, int8=True)
    o2 = g_i8.generate_int8(prompt, next_emb, 12)
    print("  [Python int8-KV] 生成确定性 不一致=%d/12" % sum(1 for a, b in zip(o1, o2) if a != b))
    print("  [Python int8-KV 确定性] %s" % ("PASS" if o1 == o2 else "FAIL"))
    g_fp.free(); g_i8.free()
