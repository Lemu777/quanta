#include "q_io.h"
#include <stdio.h>
#include <string.h>
#include <stdint.h>

/* 格式常量已上移到 q_io.h（v7）：下游需要在加载前判断兼容性，不该只藏在实现里 */

/* FNV-1a 32 位哈希：架构指纹（参数名 + 形状 + 尺寸） */
static uint32_t fnv1a(const void *buf, size_t len, uint32_t h) {
    const unsigned char *p = (const unsigned char *)buf;
    for (size_t i = 0; i < len; i++) { h ^= p[i]; h *= 16777619u; }
    return h;
}

uint32_t q_model_arch_hash(const Model *m) {
    uint32_t h = 2166136261u;
    for (int i = 0; i < m->nparams; i++) {
        Var *v = m->params[i];
        const char *nm = v->name ? v->name : "param";
        h = fnv1a(nm, strlen(nm), h);
        int nd = v->data->ndim;
        h = fnv1a(&nd, sizeof(nd), h);
        h = fnv1a(v->data->shape, sizeof(int) * (size_t)nd, h);
        int sz = v->data->size;
        h = fnv1a(&sz, sizeof(sz), h);
    }
    return h;
}

const char *q_io_strerror(int code) {
    switch (code) {
        case 0:          return "ok";
        case QIO_E_IO:      return "IO 错误（文件打开/读写失败）";
        case QIO_E_MAGIC:   return "magic 不符（非 quanta 模型文件）";
        case QIO_E_VERSION: return "版本过新，无法识别";
        case QIO_E_NPARAMS: return "参数个数与模型不符";
        case QIO_E_SHAPE:   return "参数形状与模型不符";
        case QIO_E_ARCH:    return "架构指纹（arch_hash）与模型不符";
        default:            return "未知错误";
    }
}

static int write_str(FILE *f, const char *s) {
    unsigned char len = (unsigned char)(s ? strlen(s) : 0);
    if (fwrite(&len, 1, 1, f) != 1) return -1;
    if (len && fwrite(s, 1, len, f) != len) return -1;
    return 0;
}
static int read_str(FILE *f, char *buf, int bufsz) {
    unsigned char len = 0;
    if (fread(&len, 1, 1, f) != 1) return -1;
    if (len >= bufsz) return -1;   /* 长度超出缓冲：显式拒绝，杜绝越界写（防御：bufsz 将来可缩小） */
    if (len && fread(buf, 1, len, f) != len) return -1;
    buf[len] = '\0';
    return 0;
}

/* 写入单个参数（v2：附带显式 size 字段） */
static int write_param(FILE *f, const Var *v) {
    const char *name = v->name ? v->name : "param";
    int ndim = v->data->ndim, size = v->data->size;
    int ok = 0;
    ok |= write_str(f, name);
    ok |= (fwrite(&ndim, sizeof(ndim), 1, f) != 1);
    ok |= (fwrite(v->data->shape, sizeof(int), (size_t)ndim, f) != (size_t)ndim);
    ok |= (fwrite(&size, sizeof(size), 1, f) != 1);
    ok |= (fwrite(v->data->data, sizeof(float), (size_t)size, f) != (size_t)size);
    return ok ? -1 : 0;
}

int q_save_model(const Model *m, const char *path) {
    FILE *f = fopen(path, "wb");
    if (!f) return QIO_E_IO;
    unsigned int magic = QNTA_MAGIC, ver = QNTA_FMT_CUR, flags = 0;
    int n = m->nparams;
    uint32_t arch = q_model_arch_hash(m);
    int ok = 0;
    ok |= (fwrite(&magic, sizeof(magic), 1, f) != 1);
    ok |= (fwrite(&ver,   sizeof(ver),   1, f) != 1);
    ok |= (fwrite(&flags, sizeof(flags), 1, f) != 1);
    ok |= (fwrite(&n,     sizeof(n),     1, f) != 1);
    ok |= (fwrite(&arch,  sizeof(arch),  1, f) != 1);
    for (int i = 0; i < n && !ok; i++) ok |= (write_param(f, m->params[i]) != 0);
    int ret = ok ? QIO_E_IO : 0;
    if (fclose(f) != 0) ret = QIO_E_IO;
    return ret;
}

/* 按序号把文件中的参数值填入 model（形状校验），不读 data 之外的字段 */
static int read_params_into(FILE *f, Model *m, int n, int with_size_field) {
    for (int i = 0; i < n; i++) {
        char nm[256]; int ndim = 0;
        if (read_str(f, nm, sizeof(nm)) != 0) return QIO_E_IO;
        if (fread(&ndim, sizeof(ndim), 1, f) != 1) return QIO_E_IO;
        /* v8 安全修复（夜间发现 H2，P18 模糊命中）：ndim 来自文件，此前直接
         * fread 进 `int shape[8]`——把 size 字段改成 >8 就是栈溢出（ASan 实证）。
         * 一切磁盘数据都是敌意输入：先验 ndim 域，再读形状。 */
        if (ndim < 1 || ndim > Q_MAX_DIM) { return QIO_E_SHAPE; }
        int shape[Q_MAX_DIM];
        if ((int)fread(shape, sizeof(int), (size_t)ndim, f) != ndim) return QIO_E_IO;
        /* 形状元素也须为正（后续 size 相乘会溢出成负/0，一切以模型侧 size 为准） */
        {
            long prod = 1;
            for (int d = 0; d < ndim; d++) {
                if (shape[d] <= 0) return QIO_E_SHAPE;
                prod *= shape[d];
                if (prod > (1L << 40)) return QIO_E_SHAPE;   /* 荒谬尺寸早退，防乘法溢出 */
            }
        }
        int size = m->params[i]->data->size;
        if (with_size_field) {
            int disk_size = 0;
            if (fread(&disk_size, sizeof(disk_size), 1, f) != 1) return QIO_E_IO;
            if (disk_size != size) return QIO_E_SHAPE;
        }
        int match = (ndim == m->params[i]->data->ndim);
        for (int d = 0; d < ndim && match; d++)
            if (shape[d] != m->params[i]->data->shape[d]) match = 0;
        if (!match) return QIO_E_SHAPE;
        if ((int)fread(m->params[i]->data->data, sizeof(float), (size_t)size, f) != size)
            return QIO_E_IO;
    }
    return 0;
}

int q_load_model(Model *m, const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) return QIO_E_IO;
    unsigned int magic = 0, ver = 0;
    if (fread(&magic, sizeof(magic), 1, f) != 1 || magic != QNTA_MAGIC) { fclose(f); return QIO_E_MAGIC; }
    if (fread(&ver, sizeof(ver), 1, f) != 1) { fclose(f); return QIO_E_IO; }

    int rc = 0;
    if (ver == QNTA_FMT_V1) {
        /* 迁移分支：旧 v1 文件无 flags/arch_hash，按原布局只读参数 */
        int n = 0;
        if (fread(&n, sizeof(n), 1, f) != 1) { fclose(f); return QIO_E_IO; }
        if (n < 0 || n != m->nparams) { fclose(f); return QIO_E_NPARAMS; }
        rc = read_params_into(f, m, n, 0);
    } else if (ver == QNTA_FMT_V2) {
        unsigned int flags = 0; int n = 0; uint32_t arch = 0;
        if (fread(&flags, sizeof(flags), 1, f) != 1) { fclose(f); return QIO_E_IO; }
        (void)flags;
        if (fread(&n, sizeof(n), 1, f) != 1) { fclose(f); return QIO_E_IO; }
        if (fread(&arch, sizeof(arch), 1, f) != 1) { fclose(f); return QIO_E_IO; }
        if (n < 0 || n != m->nparams) { fclose(f); return QIO_E_NPARAMS; }
        if (arch != q_model_arch_hash(m)) { fclose(f); return QIO_E_ARCH; }
        rc = read_params_into(f, m, n, 1);
    } else {
        fclose(f); return QIO_E_VERSION;   /* 未来版本：明确失败，不静默错读 */
    }
    fclose(f);
    return rc;
}

int q_save_var(const Var *v, const char *path) {
    Model m; m.params = (Var **)&v; m.nparams = 1;
    return q_save_model(&m, path);
}
int q_load_var(Var *v, const char *path) {
    Model m; m.params = (Var **)&v; m.nparams = 1;
    return q_load_model(&m, path);
}
