#include <cstdio>
#include <vector>

#include "tinyinfer.h"

int main() {
    std::vector<float> v = {1.5f, 2.5f, 3.0f};
    std::printf("tinyinfer %s\n", ti_version());
    std::printf("sum = %.2f\n", ti_sum(v.data(), static_cast<int>(v.size())));
    return 0;
}