#pragma once

#include "cuda_octomap/export.h"
#include "cuda_octomap/types.h"

#include <vector>

namespace cuda_octomap {

CUDA_OCTOMAP_API std::vector<Vec3> makeFakeScan(const Pose& pose, double radius, int points_per_layer);

}  // namespace cuda_octomap
