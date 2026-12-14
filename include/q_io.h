#ifndef Q_IO_H
#define Q_IO_H

#include "q_layers.h"
#include <stdint.h>

/* 版本化模型二进制序列化：断点保存 / 推理部署 / 在线学习续训。
 *
 * 磁盘布局（宿主字节序，C 原生布局；跨机需一致端序，调用方负责）：
 *   magic(4B "QNTA") | fmt_version(u32) | [v2+] flags(u32) | nparams(i32)
 *     | [v2+] arch_hash(u32)                       <- 架构指纹，载入时校验
 *     | 逐参数: name_len(u8)+name | ndim(i32) | shape[ndim](i32)
 *              | [v2+] size(i32) | data[size](f32)
 *
 * 版本与迁移：
 *   v1：magic|ver=1|nparams|参数（无 flags / arch_hash）。
 *   v2（当前）：在 nparams 前插入 flags 与 arch_hash，每个参数增加显式 size 字段。
 *   新读取器对 v1 文件走迁移分支（只读参数、跳过 arch_hash 校验），保证旧检查点可载入；
 *   遇到未来版本（>当前）返回 QIO_E_VERSION 以明确失败，而非静默错读。
 *
 * 错误码（负数，0=成功）：
 *   QIO_E_IO        -1   文件打开/读写失败
 *   QIO_E_MAGIC    -2   文件头 magic 不符（非 quanta 模型）
 *   QIO_E_VERSION  -3   版本过新，无法识别
 *   QIO_E_NPARAMS  -4   参数个数与当前模型不符
 *   QIO_E_SHAPE    -5   某参数形状与当前模型不符
 *   QIO_E_ARCH     -6   v2 arch_hash 与当前模型架构不符
 */

#define QIO_E_IO      -1
#define QIO_E_MAGIC   -2
#define QIO_E_VERSION -3

/* ---- 文件格式常量（v7 从 q_io.c 上移，供下游做加载前兼容性判断）----
 * QNTA_FMT_V1：早期无 flags/架构哈希的布局；V2：当前，带 flags + 架构哈希 + 参数量。
 * 读取端自动迁移 V1→V2；遇到比 QNTA_FMT_CUR 更新的版本返回 QIO_E_VERSION 而非静默错读。 */
#define QNTA_MAGIC   0x41544e51u   /* 'Q' 'N' 'T' 'A' 小端 */
#define QNTA_FMT_V1  1
#define QNTA_FMT_V2  2
#define QNTA_FMT_CUR QNTA_FMT_V2
#define QIO_E_NPARAMS -4
#define QIO_E_SHAPE   -5
#define QIO_E_ARCH    -6

int  q_save_model(const Model *m, const char *path);   /* 写 v2 格式 */
int  q_load_model(Model *m, const char *path);         /* 按版本迁移载入（兼容 v1） */
int  q_save_var  (const Var *v, const char *path);     /* 单参数片段存取 */
int  q_load_var  (Var *v, const char *path);

uint32_t q_model_arch_hash(const Model *m);           /* 架构指纹（名称+形状） */
const char *q_io_strerror(int code);                  /* 错误码→可读串 */

#endif
