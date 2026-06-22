#include "simulated_scan.h"

#include <cmath>
#include <vector>

namespace cuda_octomap {

std::vector<Vec3> makeSimulatedScan(
    const Pose& pose,
    double max_range,
    std::size_t num_points,
    double min_range_fraction
) {
    constexpr double PI = 3.14159265358979323846;
    constexpr double GOLDEN_RATIO = 0.61803398874989484820;

    if (num_points == 0 || max_range <= 0.0) {
        return {};
    }

    const double min_range = std::max(0.0, min_range_fraction) * max_range;
    const double range_span = std::max(0.0, max_range - min_range);

    std::vector<Vec3> cloud;
    cloud.reserve(num_points);

    for (std::size_t i = 0; i < num_points; ++i) {
        const double t = (static_cast<double>(i) + 0.5) / static_cast<double>(num_points);
        const double az = 2.0 * PI * std::fmod(t + GOLDEN_RATIO * static_cast<double>(i), 1.0);
        const double cos_el = 1.0 - 2.0 * t;
        const double sin_el = std::sqrt(std::max(0.0, 1.0 - cos_el * cos_el));
        const double range = min_range + range_span * std::fmod(GOLDEN_RATIO * static_cast<double>(i + 1), 1.0);

        cloud.push_back({
            pose.x + range * sin_el * std::cos(az),
            pose.y + range * sin_el * std::sin(az),
            pose.z + range * cos_el
        });
    }
    return cloud;
}

}  // namespace cuda_octomap
