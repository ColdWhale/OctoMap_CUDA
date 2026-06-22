#pragma once

#include <cstdint>

namespace cuda_octomap {

inline constexpr unsigned OCTOMAP_TREE_DEPTH = 16;
inline constexpr unsigned CHUNK_LOG2 = 4;
inline constexpr unsigned CHUNK_SIZE = 1u << CHUNK_LOG2;
inline constexpr unsigned LOCAL_MASK = CHUNK_SIZE - 1u;
inline constexpr unsigned VOXELS_PER_CHUNK = CHUNK_SIZE * CHUNK_SIZE * CHUNK_SIZE;
inline constexpr uint64_t EMPTY_CHUNK_KEY = 0xFFFFFFFFFFFFFFFFULL;

inline constexpr int LOG_ODDS_SCALE = 1000;
inline constexpr int LOG_OCC_DELTA = 850;
inline constexpr int LOG_FREE_DELTA = -400;
inline constexpr int LOG_MIN = -4000;
inline constexpr int LOG_MAX = 4000;

}  // namespace cuda_octomap
