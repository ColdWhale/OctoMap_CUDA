#pragma once

#include "cuda_octomap/types.h"

#include <cstddef>
#include <vector>

namespace cuda_octomap {

std::vector<Vec3> makeSimulatedScan(
    const Pose& pose,
    double max_range,
    std::size_t num_points,
    double min_range_fraction = 0.05);

}  // namespace cuda_octomap
