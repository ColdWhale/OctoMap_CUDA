#include "cuda_octomap/fake_scan.h"

#include <cmath>
#include <vector>

namespace cuda_octomap {

std::vector<Vec3> makeFakeScan(const Pose& pose, double radius, int points_per_layer) {
    constexpr double PI = 3.14159265358979323846;
    std::vector<Vec3> cloud;
    cloud.reserve(static_cast<size_t>(points_per_layer) * 3);

    const double z_offsets[3] = {-0.35, 0.0, 0.35};
    const double radius_scale[3] = {1.0, 0.9, 0.8};
    for (int layer = 0; layer < 3; ++layer) {
        for (int i = 0; i < points_per_layer; ++i) {
            double a = 2.0 * PI * static_cast<double>(i) / static_cast<double>(points_per_layer);
            double r = radius * radius_scale[layer]
                     + 1.2 * std::sin(3.0 * a)
                     + 0.7 * std::cos(7.0 * a);
            cloud.push_back({
                pose.x + r * std::cos(a),
                pose.y + r * std::sin(a),
                pose.z + z_offsets[layer]
            });
        }
    }
    return cloud;
}

}  // namespace cuda_octomap
