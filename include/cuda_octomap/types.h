#pragma once

#include "cuda_octomap/export.h"

#include <cstdint>

namespace cuda_octomap {

struct CUDA_OCTOMAP_API Vec3 {
    double x = 0.0;
    double y = 0.0;
    double z = 0.0;
};

struct CUDA_OCTOMAP_API Pose {
    double x = 0.0;
    double y = 0.0;
    double z = 0.0;
};

struct Key3u16 {
    uint16_t x = 0;
    uint16_t y = 0;
    uint16_t z = 0;
};

struct DeviceChunkHashEntry {
    uint64_t key;
    int index;
};

struct LeafKeyParams {
    double resolution_factor = 0.0;
    unsigned tree_max_val = 0;
    unsigned max_scaled_key = 0;
};

}  // namespace cuda_octomap
