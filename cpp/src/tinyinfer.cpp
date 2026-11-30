#include "tinyinfer.h"

const char* ti_version(void) { return "0.2.0-dev"; }

float ti_sum(const float* x, int n) {
    float s = 0.0f;
    for (int i = 0; i < n; ++i) {
        s += x[i];
    }
    return s;
}