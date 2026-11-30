#pragma once

#ifdef __cplusplus
extern "C" {
#endif

// Library version, e.g. "0.2.0-dev"
const char* ti_version(void);

// Sum of n floats: a tiny function to test calling C++ from Python
float ti_sum(const float* x, int n);

#ifdef __cplusplus
}
#endif