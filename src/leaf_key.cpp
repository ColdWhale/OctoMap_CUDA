#include "cuda_octomap/leaf_key.h"

#include "cuda_octomap/key_packing.cuh"

#include <octomap/octomap_types.h>

#include <cmath>
#include <stdexcept>
#include <unordered_set>

namespace cuda_octomap {

LeafKeyParams makeLeafKeyParams(const octomap::OcTree& tree, double resolution) {
    LeafKeyParams params;
    params.resolution_factor = 1.0 / resolution;
    octomap::OcTreeKey origin_key;
    if (!tree.coordToKeyChecked(octomap::point3d(0.f, 0.f, 0.f), origin_key)) {
        throw std::runtime_error("OctoMap origin key out of range");
    }
    params.tree_max_val = origin_key[0];
    params.max_scaled_key = 2u * params.tree_max_val;
    return params;
}

bool coordToLeafKeyChecked(
    double x, double y, double z,
    const LeafKeyParams& params,
    uint16_t& kx, uint16_t& ky, uint16_t& kz
) {
    auto axis = [&](double coord, uint16_t& key) -> bool {
        int scaled = static_cast<int>(std::floor(params.resolution_factor * coord))
                   + static_cast<int>(params.tree_max_val);
        if (scaled < 0 || static_cast<unsigned>(scaled) >= params.max_scaled_key) {
            return false;
        }
        key = static_cast<uint16_t>(scaled);
        return true;
    };
    return axis(x, kx) && axis(y, ky) && axis(z, kz);
}

bool worldToLeafKeyFast(const Vec3& p, const LeafKeyParams& params, uint64_t& packed) {
    uint16_t kx, ky, kz;
    if (!coordToLeafKeyChecked(p.x, p.y, p.z, params, kx, ky, kz)) {
        return false;
    }
    packed = packLeafKey(kx, ky, kz);
    return true;
}

Vec3 clipEndpoint(const Vec3& origin, const Vec3& endpoint, double max_range) {
    Vec3 d{endpoint.x - origin.x, endpoint.y - origin.y, endpoint.z - origin.z};
    double len = std::sqrt(d.x * d.x + d.y * d.y + d.z * d.z);
    if (len <= 1e-12 || max_range <= 0.0 || len <= max_range) {
        return endpoint;
    }
    const double s = max_range / len;
    return {origin.x + d.x * s, origin.y + d.y * s, origin.z + d.z * s};
}

void packRayEndKeysParallel(
    const std::vector<Vec3>& points_world,
    const Vec3& origin,
    double max_range_m,
    const LeafKeyParams& params,
    std::vector<uint64_t>& out_end_keys
) {
    const size_t n = points_world.size();
    std::vector<uint64_t> scratch(n);
    std::vector<uint8_t> valid(n, 0);

#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if(n > 4096)
#endif
    for (ptrdiff_t i = 0; i < static_cast<ptrdiff_t>(n); ++i) {
        const size_t idx = static_cast<size_t>(i);
        const Vec3 clipped = clipEndpoint(origin, points_world[idx], max_range_m);
        uint16_t kx, ky, kz;
        if (!coordToLeafKeyChecked(clipped.x, clipped.y, clipped.z, params, kx, ky, kz)) {
            continue;
        }
        scratch[idx] = packLeafKey(kx, ky, kz);
        valid[idx] = 1;
    }

    out_end_keys.clear();
    out_end_keys.reserve(n);
    for (size_t i = 0; i < n; ++i) {
        if (valid[i]) {
            out_end_keys.push_back(scratch[i]);
        }
    }
}

namespace {

void collectChunkKeysAlongRayImpl(
    uint64_t start_key,
    uint64_t end_key,
    std::unordered_set<uint64_t>& out
) {
    uint16_t sx_u, sy_u, sz_u;
    uint16_t ex_u, ey_u, ez_u;
    unpackLeafKey(start_key, sx_u, sy_u, sz_u);
    unpackLeafKey(end_key, ex_u, ey_u, ez_u);

    int x = static_cast<int>(sx_u);
    int y = static_cast<int>(sy_u);
    int z = static_cast<int>(sz_u);
    const int ex = static_cast<int>(ex_u);
    const int ey = static_cast<int>(ey_u);
    const int ez = static_cast<int>(ez_u);

    const int dx = ex - x;
    const int dy = ey - y;
    const int dz = ez - z;

    const int step_x = (dx > 0) - (dx < 0);
    const int step_y = (dy > 0) - (dy < 0);
    const int step_z = (dz > 0) - (dz < 0);

    const double inf = 1.0 / 0.0;
    const double t_delta_x = step_x == 0 ? inf : 1.0 / std::fabs(static_cast<double>(dx));
    const double t_delta_y = step_y == 0 ? inf : 1.0 / std::fabs(static_cast<double>(dy));
    const double t_delta_z = step_z == 0 ? inf : 1.0 / std::fabs(static_cast<double>(dz));

    double t_max_x = step_x == 0 ? inf : t_delta_x;
    double t_max_y = step_y == 0 ? inf : t_delta_y;
    double t_max_z = step_z == 0 ? inf : t_delta_z;

    auto add = [&](int vx, int vy, int vz) {
        out.insert(chunkKeyFromLeaf(
            static_cast<uint16_t>(vx),
            static_cast<uint16_t>(vy),
            static_cast<uint16_t>(vz)));
    };

    if (x == ex && y == ey && z == ez) {
        add(x, y, z);
        return;
    }

    const int max_steps = std::abs(dx) + std::abs(dy) + std::abs(dz) + 3;
    for (int i = 0; i < max_steps; ++i) {
        add(x, y, z);
        if (x == ex && y == ey && z == ez) {
            break;
        }

        if (t_max_x <= t_max_y && t_max_x <= t_max_z) {
            x += step_x;
            t_max_x += t_delta_x;
        } else if (t_max_y <= t_max_x && t_max_y <= t_max_z) {
            y += step_y;
            t_max_y += t_delta_y;
        } else {
            z += step_z;
            t_max_z += t_delta_z;
        }
    }
}

}  // namespace

void collectChunkKeysAlongRay(
    uint64_t start_key,
    uint64_t end_key,
    std::unordered_set<uint64_t>& out
) {
    collectChunkKeysAlongRayImpl(start_key, end_key, out);
}

void collectChunkKeysForRays(
    uint64_t origin_key,
    const std::vector<uint64_t>& end_keys,
    std::unordered_set<uint64_t>& out
) {
    const size_t n = end_keys.size();
    out.reserve(out.size() + n / 8 + 1);

#if defined(_OPENMP)
#pragma omp parallel if(n > 512)
    {
        std::unordered_set<uint64_t> local;
        local.reserve(n / 16 + 1);
#pragma omp for schedule(static)
        for (ptrdiff_t i = 0; i < static_cast<ptrdiff_t>(n); ++i) {
            collectChunkKeysAlongRayImpl(origin_key, end_keys[static_cast<size_t>(i)], local);
        }
#pragma omp critical
        {
            out.insert(local.begin(), local.end());
        }
    }
#else
    for (uint64_t end_key : end_keys) {
        collectChunkKeysAlongRayImpl(origin_key, end_key, out);
    }
#endif
}

octomap::OcTreeKey toOctoKeyFromLeafPacked(uint64_t leaf_key) {
    uint16_t kx, ky, kz;
    unpackLeafKey(leaf_key, kx, ky, kz);
    return octomap::OcTreeKey(kx, ky, kz);
}

}  // namespace cuda_octomap
