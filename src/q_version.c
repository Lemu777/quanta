/* q_version.c — 版本元信息（v7 新增），见 q_version.h 的设计说明 */
#include "q_version.h"

const char *q_version(void) { return Q_VERSION_STRING; }

int q_version_num(void) {
    return Q_VERSION_MAJOR * 10000 + Q_VERSION_MINOR * 100 + Q_VERSION_PATCH;
}
