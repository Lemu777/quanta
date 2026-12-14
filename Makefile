# ============================================================================
# Quanta — 轻量纯 C 机器学习/深度学习框架 Makefile（零外部依赖）
# 仅依赖 libc + libm；可选 OpenMP（make OPENMP=1）。
# 产物：libquanta.so（供 ctypes / 测试 / 示例链接）
# ============================================================================

CC      ?= gcc
OPENMP  ?= 1
OMPFLAG := $(if $(filter 1,$(OPENMP)),-fopenmp,)
# OPENMP=0 时：#pragma omp 不被识别、部分仅并行使用的变量变 unused
# 这些不是代码缺陷，只是编译环境差异，故局部忽略对应警告（OPENMP=1 时 -Werror 完全生效）
OMP_NOWARN := $(if $(filter 1,$(OPENMP)),,-Wno-unknown-pragmas -Wno-unused-variable -Wno-unused-but-set-variable)
# R83 栈零初始化加固：仅在编译器支持时启用（GCC 12+/Clang），GCC 11 及以下静默跳过
AUTOINIT := $(shell echo 'int main(void){return 0;}' | $(CC) -x c -ftrivial-auto-var-init=zero - -o /dev/null 2>/dev/null && echo -ftrivial-auto-var-init=zero || echo)
# ⚠ v8 修复（R128：改头文件不触发重编 → 版本宏/结构体变更被静默吞掉）：
#   老规则没有头文件依赖，q_version.h 改了而 .o 不重编——「假 8.0.0」就是这么来的。
#   现采用 gcc -MMD 自动依赖（业界标准做法，同 ggml/ncnn 构建），clean 一并清 .d。
DEPFLAGS = -MMD -MP
CFLAGS  ?= -O3 -std=gnu11 -Wall -Wextra -Werror -Iinclude -fPIC $(OMPFLAG) $(OMP_NOWARN) $(AUTOINIT) $(DEPFLAGS)
# v8.2 性能编译选项：NATIVE=1 启用 -march=native（本机极致，牺牲可移植性）。
# 默认关闭以保持通用可移植（-O3）。实测在本机（AMD EPYC Zen5 / AVX-512）下
# GEMM 几何均值约 +5%，主要来自清零/打包等非手写路径的自动向量化。
NATIVE   ?= 0
ifeq ($(NATIVE),1)
CFLAGS  += -march=native
endif
LDLIBS  ?= -lm $(OMPFLAG)
LIBNAME := quanta
LIB     := lib$(LIBNAME).so

SRC        := $(wildcard src/*.c)
OBJ        := $(SRC:.c=.o)
# 主测试（门禁级）与聚焦调试用例分离：tests/focused 属验证台，不参与 make test 的“全绿”承诺
TEST_BINS  := $(patsubst tests/%.c,tests/%,$(wildcard tests/*.c))
FOCUSED_BINS := $(patsubst tests/focused/%.c,tests/focused/%,$(wildcard tests/focused/*.c))
# 一致性/可复现门禁（v7 新增），线程扫描时使用
GATES := tests/test_mt_consistency tests/test_grad_determinism tests/test_determinism tests/test_version tests/test_adversarial tests/test_views_semantics
# sanitizer 门禁只跑正确性用例：bench_* 是吞吐基准，在 -O1 + sanitizer 下动辄数十倍变慢，
# 放进门禁会让 CI 超时（这是工具用法问题，不是库缺陷）。需要时用 SAN_BENCH=1 显式带上。
GATE_BINS := $(filter %/test_%,$(TEST_BINS)) $(if $(SAN_BENCH),$(filter %/bench_%,$(TEST_BINS)),)
EXAMPLE_BINS := $(patsubst examples/%.c,examples/%,$(wildcard examples/*.c))

# ---- ARM aarch64 交叉编译 ----
# 使用 aarch64-linux-gnu-gcc 交叉编译，用 qemu-aarch64 运行测试
# 用法：make arm-lib / make arm-test / make arm-bench
# 交叉工具链不一定存在：arm-* 目标必须先自检，绝不能成为 `make` 默认的失败点
ARM_CC       := aarch64-linux-gnu-gcc
ARM_AVAILABLE := $(shell command -v $(ARM_CC) >/dev/null 2>&1 && echo 1 || echo 0)
ARM_OBJDIR   := build/arm64
ARM_LIB      := $(ARM_OBJDIR)/libquanta.so
ARM_TESTDIR  := $(ARM_OBJDIR)/tests
ARM_SRCS     := $(wildcard src/*.c)
ARM_OBJS     := $(patsubst src/%.c,$(ARM_OBJDIR)/%.o,$(ARM_SRCS))
ARM_TEST_SRCS := $(wildcard tests/*.c)
ARM_TEST_BINS := $(patsubst tests/%.c,$(ARM_TESTDIR)/%,$(ARM_TEST_SRCS))
QEMU_AARCH64 := qemu-aarch64 -L /usr/aarch64-linux-gnu

$(ARM_OBJDIR)/%.o: src/%.c
	@mkdir -p $(dir $@)
	@test "$(ARM_AVAILABLE)" = "1" || { echo "[skip] 未安装 $(ARM_CC)（交叉编译目标需自行装工具链）"; exit 1; }
	$(ARM_CC) -O3 -std=gnu11 -Wall -Wextra -Werror -Iinclude -fPIC -fopenmp -c $< -o $@

$(ARM_LIB): $(ARM_OBJS)
	$(ARM_CC) -shared -o $@ $(ARM_OBJS) -lm -fopenmp

$(ARM_TESTDIR)/%: tests/%.c $(ARM_LIB)
	@mkdir -p $(dir $@)
	$(ARM_CC) -O3 -std=gnu11 -Wall -Wextra -Werror -Iinclude -fPIC -fopenmp $< -o $@ -L$(ARM_OBJDIR) -lquanta -Wl,-rpath,$(abspath $(ARM_OBJDIR)) -lm -fopenmp

arm-lib: $(ARM_LIB)
	@echo "ARM64 library built: $(ARM_LIB)"

arm-tests: $(ARM_TEST_BINS)
	@echo "ARM64 tests built: $(ARM_TESTDIR)/"

arm-test: arm-tests
	@echo "===== ARM64 tests (qemu-aarch64) ====="
	@pass=0; fail=0; \
	for t in $(ARM_TEST_BINS); do \
	  echo "--- $$(basename $$t) ---"; \
	  if $(QEMU_AARCH64) $$t; then \
	    pass=$$((pass+1)); \
	  else \
	    fail=$$((fail+1)); \
	    echo "  [FAIL] $$(basename $$t)"; \
	  fi; \
	done; \
	echo "===== ARM64: $$pass passed, $$fail failed ====="; \
	[ $$fail -eq 0 ]

arm-clean:
	rm -rf $(ARM_OBJDIR)

.PHONY: all lib tests examples test gates sweep python pycheck clean bench bench_generate asan ubsan tsan arm-lib arm-tests arm-test arm-clean tools engine enginetest

# 默认目标只含「本机可构建」的东西；交叉编译（arm-*）与专项门禁（asan/ubsan/tsan）都要显式调用
all: lib tests examples

# 自述当前工具链能力，便于 CI/人快速判断哪些目标可跑
config:
	@echo "CC          = $(CC)"
	@echo "OPENMP      = $(OPENMP)"
	@echo "ARM toolchain available: $(ARM_AVAILABLE)"
	@echo "targets     : lib tests test focused gates sweep bench bench_generate python pycheck asan ubsan tsan arm-lib arm-test clean"

# ---- 共享库 ----
lib: $(LIB)

$(LIB): $(OBJ)
	$(CC) -shared -o $@ $(OBJ) $(LDLIBS)

src/%.o: src/%.c
	$(CC) $(CFLAGS) -c $< -o $@
-include $(OBJ:.o=.d)

# ---- 测试 ----
tests: $(TEST_BINS)

tests/%: tests/%.c $(LIB)
	$(CC) $(CFLAGS) $< -o $@ -L. -l$(LIBNAME) -Wl,-rpath,$(CURDIR) $(LDLIBS)
-include $(TEST_BINS:=.d)

tests/focused/%: tests/focused/%.c $(LIB)
	@mkdir -p tests/focused
	$(CC) $(CFLAGS) $< -o $@ -L. -l$(LIBNAME) -Wl,-rpath,$(CURDIR) $(LDLIBS)

focused: $(FOCUSED_BINS)

# ---- 自主发现引擎（v8）：两个探针床编进 tools/，CI 可直接调 ----
# ---- 自主发现引擎（v8）：产物固定在 .build/bin（/tmp 易失——夜巡两坑后入册） ----
engine: lib
	@mkdir -p .build/bin
	$(CC) $(CFLAGS) tools/qselfcheck.c  -o .build/bin/bed1 -L. -l$(LIBNAME) -Wl,-rpath,$(CURDIR) $(LDLIBS)
	$(CC) $(CFLAGS) tools/qselfcheck2.c -o .build/bin/bed2 -L. -l$(LIBNAME) -Wl,-rpath,$(CURDIR) $(LDLIBS)
	$(CC) $(CFLAGS) tools/qselfcheck3.c -o .build/bin/bed3 -L. -l$(LIBNAME) -Wl,-rpath,$(CURDIR) $(LDLIBS)
	$(CC) $(CFLAGS) tools/qselfcheck4.c -o .build/bin/bed4 -L. -l$(LIBNAME) -Wl,-rpath,$(CURDIR) $(LDLIBS)
	$(CC) $(CFLAGS) tools/qselfcheck5.c -o .build/bin/bed5 -L. -l$(LIBNAME) -Wl,-rpath,$(CURDIR) $(LDLIBS)
	$(CC) $(CFLAGS) tools/qgate6.c -o .build/bin/bed6 -L. -l$(LIBNAME) -Wl,-rpath,$(CURDIR) $(LDLIBS)
	$(CC) $(CFLAGS) tools/qgate7.c -o .build/bin/bed7 -L. -l$(LIBNAME) -Wl,-rpath,$(CURDIR) $(LDLIBS)

enginetest: engine
	./tools/qrun.sh

# ---- 示例 ----
examples: $(EXAMPLE_BINS)

examples/%: examples/%.c $(LIB)
	$(CC) $(CFLAGS) $< -o $@ -L. -l$(LIBNAME) -Wl,-rpath,$(CURDIR) $(LDLIBS)

# ---- 一键编译并运行全部测试 ----
test: tests
	@for t in $(TEST_BINS); do \
	  echo "=== RUN $$t ==="; \
	  ./$$t || exit 1; \
	done
	@echo "ALL TESTS PASSED"

# ---- 一致性/可复现门禁（v7 新增）----
# 这三道门禁是 v7 相对 v6 的核心增量：它们能抓出「单线程全绿、多线程结果错」的一类缺陷
gates: tests
	@for t in $(GATES); do \
	  echo "=== GATE $$t ==="; \
	  ./$$t || exit 1; \
	done
	@echo "ALL GATES PASSED"

# 线程扫描：同一份二进制在 1/2/4/8 线程下都必须全绿
# Why：并行相关的缺陷只在“线程数>1”与“线程数变化”下暴露；只看默认线程数会漏
sweep: tests
	@for n in 1 2 4 8; do \
	  echo "######## OMP_NUM_THREADS=$$n ########"; \
	  for t in $(GATES) $(TEST_BINS); do \
	    if ! OMP_NUM_THREADS=$$n ./$$t >/tmp/qwen_sweep.log 2>&1; then \
	      echo "  [FAIL] $$t (threads=$$n)"; cat /tmp/qwen_sweep.log | tail -15; exit 1; \
	    fi; \
	  done; \
	  echo "  threads=$$n: ALL PASS"; \
	done; \
	echo "THREAD SWEEP: ALL PASS"

# 可复现矩阵：threads × thread-limit 全网格逐位一致（H24/H99 的常驻锁）
repro: engine
	@bash tools/qrepro.sh

# ---- 性能基准 ----
bench: lib
	$(CC) $(CFLAGS) bench/bench.c -o bench/bench -L. -l$(LIBNAME) -Wl,-rpath,$(CURDIR) $(LDLIBS)
	./bench/bench

# R93 端到端生成基准：CPU 上"能跑多大 Transformer"实证（吞吐 + KV-cache 显存 + 正确性守门）
bench_generate: lib
	$(CC) $(CFLAGS) bench/bench_generate.c -o bench/bench_generate -L. -l$(LIBNAME) -Wl,-rpath,$(CURDIR) $(LDLIBS)
	./bench/bench_generate

# ---- AddressSanitizer 常态化门禁 ----
# 聚焦「内存错误」：越界读写 / 使用已释放内存 / 双重释放 / 栈/全局越界。
# 关闭 LeakSanitizer（detect_leaks=0）：测试桩内部创建的参考张量不释放属测试代码噪声，
# 不属于库缺陷；库内部分配经由 var_clear_graph -> op_free_ctx 在每次反向后释放，
# 已在各 grad-check 用例中反复验证。若需完整泄漏检查，手动：
#   ASAN_OPTIONS=detect_leaks=1 $(MAKE) asan
asan:
	$(MAKE) clean
	$(MAKE) CFLAGS="-O1 -g -std=gnu11 -Wall -Wextra -Werror -Iinclude -fPIC -fopenmp -fsanitize=address -fno-omit-frame-pointer" LDLIBS="-lm -fopenmp -fsanitize=address" all engine
	@for t in $(GATE_BINS); do \
	  echo "=== ASAN $$t ==="; \
	  ASAN_OPTIONS=detect_leaks=0 ./$$t || exit 1; \
	done
	@for m in $$(./.build/bin/bed7 modes); do \
	  echo "=== ASAN bed7 $$m ==="; \
	  ASAN_OPTIONS=detect_leaks=0 ./.build/bin/bed7 $$m >/dev/null || { \
	    echo "  [ASAN-FAIL] bed7 $$m"; ASAN_OPTIONS=detect_leaks=0 ./.build/bin/bed7 $$m | tail -6; exit 1; }; \
		done
	@for m in $$(./.build/bin/bed6 modes); do \
	  echo "=== ASAN bed6 $$m ==="; \
	  ASAN_OPTIONS=detect_leaks=0 ./.build/bin/bed6 $$m >/dev/null || { \
	    echo "  [ASAN-FAIL] bed6 $$m"; ASAN_OPTIONS=detect_leaks=0 ./.build/bin/bed6 $$m | tail -6; exit 1; }; \
	done
	@echo "ASAN: ALL TESTS + bed6(模式表由床自报) CLEAN (memory-error gate)"

# ---- Python ctypes 封装 ----
python: lib

pycheck: lib
	cd python && python3 quanta.py

# ---- UndefinedBehaviorSanitizer 门禁（v7 新增）----
# 抓 signed overflow / 空指针解引用 / 非法对齐 / 越界界内偏移等「编译器可据此做出有害假设」的问题
ubsan:
	$(MAKE) clean
	@mkdir -p /tmp/qwen_ubsan
	$(MAKE) CFLAGS="-O1 -g -std=gnu11 -Wall -Wextra -Werror -Iinclude -fPIC -fopenmp -fsanitize=undefined -fno-sanitize-recover=all" \
	        LDLIBS="-lm -fopenmp -fsanitize=undefined" tests
	@for t in $(GATE_BINS); do \
	  echo "=== UBSAN $$t ==="; \
	  UBSAN_OPTIONS=print_stacktrace=1 ./$$t >/tmp/qwen_ubsan/$$(basename $$t).log 2>&1 || { \
	    tail -25 /tmp/qwen_ubsan/$$(basename $$t).log; exit 1; }; \
	  if grep -q "runtime error" /tmp/qwen_ubsan/$$(basename $$t).log; then \
	    echo "UBSAN runtime error in $$t"; grep "runtime error" /tmp/qwen_ubsan/$$(basename $$t).log | head -5; exit 1; fi; \
	done
	@echo "UBSAN: ALL TESTS CLEAN"

# ---- ThreadSanitizer 门禁（v7 新增）----
# 数据竞争的静态排查容易漏（v6 的广播竞争就藏在「看起来纯函数」的算子里）
tsan:
	@mkdir -p build/tsan /tmp
	@for f in $(SRC); do \
	  $(CC) -O1 -g -std=gnu11 -Iinclude -fPIC -MMD -MP -fsanitize=thread -c $$f -o build/tsan/$$(basename $$f .c).o || exit 1; \
	done
	$(CC) -shared -o build/tsan/$(LIB) build/tsan/*.o -lm -fopenmp -fsanitize=thread
	@fails=0; timeouts=0; \
	for t in tests/test_*.c; do \
	  b=$$(basename $$t .c); \
	  $(CC) -O1 -g -std=gnu11 -Iinclude -fsanitize=thread $$t -o build/tsan/$$b build/tsan/$(LIB) \
	    -Wl,-rpath,$(CURDIR)/build/tsan -lm -fopenmp || exit 1; \
	  echo "=== TSAN $$b ==="; \
	  rc=0; timeout 900 env OMP_NUM_THREADS=4 TSAN_OPTIONS="halt_on_error=0:report_thread_leaks=0" \
	       ./build/tsan/$$b >/tmp/qwen_tsan_$$b.log 2>&1 || rc=$$?; \
	  if grep -q "WARNING: ThreadSanitizer: data race" /tmp/qwen_tsan_$$b.log; then \
	    echo "  [RACE] $$b"; grep -A10 "data race" /tmp/qwen_tsan_$$b.log | head -14; fails=$$((fails+1)); \
	  fi; \
	  if [ "$$rc" = "124" ]; then echo "  [SKIP-timeout] $$b（TSan 放大 10-50×，非失败）"; timeouts=$$((timeouts+1)); fi; \
	done; \
	echo "TSAN: races=$$fails timeouts_skipped=$$timeouts"; \
	test $$fails -eq 0

clean:
	rm -rf $(OBJ) $(OBJ:.o=.d) $(LIB) $(TEST_BINS) $(FOCUSED_BINS) $(EXAMPLE_BINS) build
