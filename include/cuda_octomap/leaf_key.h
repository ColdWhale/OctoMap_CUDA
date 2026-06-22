#pragma once

#include "cuda_octomap/export.h"
#include "cuda_octomap/types.h"

#include <octomap/OcTree.h>
#include <octomap/OcTreeKey.h>

#include <cstdint>
#include <unordered_set>
#include <vector>

namespace cuda_octomap {

CUDA_OCTOMAP_API LeafKeyParams makeLeafKeyParams(const octomap::OcTree& tree, double resolution);

CUDA_OCTOMAP_API bool coordToLeafKeyChecked(
    double x, double y, double z,
    const LeafKeyParams& params,
    uint16_t& kx, uint16_t& ky, uint16_t& kz);

CUDA_OCTOMAP_API bool worldToLeafKeyFast(const Vec3& p, const LeafKeyParams& params, uint64_t& packed);

CUDA_OCTOMAP_API Vec3 clipEndpoint(const Vec3& origin, const Vec3& endpoint, double max_range);

CUDA_OCTOMAP_API void packRayEndKeysParallel(
    const std::vector<Vec3>& points_world,
    const Vec3& origin,
    double max_range_m,
    const LeafKeyParams& params,
    std::vector<uint64_t>& out_end_keys);

CUDA_OCTOMAP_API void collectChunkKeysAlongRay(
    uint64_t start_key,
    uint64_t end_key,
    std::unordered_set<uint64_t>& out);

CUDA_OCTOMAP_API void collectChunkKeysForRays(
    uint64_t origin_key,
    const std::vector<uint64_t>& end_keys,
    std::unordered_set<uint64_t>& out);

CUDA_OCTOMAP_API octomap::OcTreeKey toOctoKeyFromLeafPacked(uint64_t leaf_key);

}  // namespace cuda_octomap
