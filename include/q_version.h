/* ============================================================
 * q_version.h — 版本与自检（v7 新增）
 *
 * 为什么要有：底座被 Python/CTypes、下游预置工程、skill 三处引用，
 * v6 的 IO 格式 / 算子语义变更只能靠人记「这份 .so 是哪版」。
 * 现在：编译期宏 + 运行期函数 + 头/库一致性自检，一处对不上立刻可见。
 *
 * 语义（严格三段 semver）：
 *   MAJOR 破坏性变更（算子数值语义、IO 格式、ABI）
 *   MINOR 向后兼容的新增能力
 *   PATCH 修复（不改语义）
 * ============================================================ */
#ifndef Q_VERSION_H
#define Q_VERSION_H

#define Q_VERSION_MAJOR 1
#define Q_VERSION_MINOR 0
#define Q_VERSION_PATCH 0

#define Q_VERSION_STRING "1.0.0"

/* 运行期版本：始终与编译期宏同源，避免头/库错配 */
const char *q_version(void);
/* 形如 MAJOR*10000 + MINOR*100 + PATCH，便于数值比较 */
int q_version_num(void);

#endif /* Q_VERSION_H */
