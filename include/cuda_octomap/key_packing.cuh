#pragma once

#include "cuda_octomap/constants.h"

#include <cstdint>

#ifdef __CUDACC__
#define CUDA_OCTOMAP_HD __host__ __device__ __forceinline__
#else
#define CUDA_OCTOMAP_HD inline
#endif

namespace cuda_octomap {

CUDA_OCTOMAP_HD uint64_t packLeafKey(uint16_t kx, uint16_t ky, uint16_t kz) {
    return static_cast<uint64_t>(kx)
         | (static_cast<uint64_t>(ky) << 16)
         | (static_cast<uint64_t>(kz) << 32);
}

CUDA_OCTOMAP_HD void unpackLeafKey(uint64_t key, uint16_t& kx, uint16_t& ky, uint16_t& kz) {
    kx = static_cast<uint16_t>(key & 0xFFFFu);
    ky = static_cast<uint16_t>((key >> 16) & 0xFFFFu);
    kz = static_cast<uint16_t>((key >> 32) & 0xFFFFu);
}

CUDA_OCTOMAP_HD uint64_t packChunkCoord(uint16_t cx, uint16_t cy, uint16_t cz) {
    return static_cast<uint64_t>(cx)
         | (static_cast<uint64_t>(cy) << 12)
         | (static_cast<uint64_t>(cz) << 24);
}

CUDA_OCTOMAP_HD void unpackChunkCoord(uint64_t key, uint16_t& cx, uint16_t& cy, uint16_t& cz) {
    cx = static_cast<uint16_t>(key & 0x0FFFu);
    cy = static_cast<uint16_t>((key >> 12) & 0x0FFFu);
    cz = static_cast<uint16_t>((key >> 24) & 0x0FFFu);
}

CUDA_OCTOMAP_HD uint64_t chunkKeyFromLeaf(uint16_t kx, uint16_t ky, uint16_t kz) {
    return packChunkCoord(
        static_cast<uint16_t>(kx >> CHUNK_LOG2),
        static_cast<uint16_t>(ky >> CHUNK_LOG2),
        static_cast<uint16_t>(kz >> CHUNK_LOG2));
}

CUDA_OCTOMAP_HD uint16_t localIndexFromLeaf(uint16_t kx, uint16_t ky, uint16_t kz) {
    uint16_t lx = static_cast<uint16_t>(kx & LOCAL_MASK);
    uint16_t ly = static_cast<uint16_t>(ky & LOCAL_MASK);
    uint16_t lz = static_cast<uint16_t>(kz & LOCAL_MASK);
    return static_cast<uint16_t>(lx | (ly << CHUNK_LOG2) | (lz << (2 * CHUNK_LOG2)));
}

CUDA_OCTOMAP_HD uint64_t leafKeyFromChunkAndLocal(uint64_t chunk_key, uint16_t local) {
    uint16_t cx, cy, cz;
    unpackChunkCoord(chunk_key, cx, cy, cz);
    uint16_t lx = static_cast<uint16_t>(local & LOCAL_MASK);
    uint16_t ly = static_cast<uint16_t>((local >> CHUNK_LOG2) & LOCAL_MASK);
    uint16_t lz = static_cast<uint16_t>((local >> (2 * CHUNK_LOG2)) & LOCAL_MASK);
    return packLeafKey(
        static_cast<uint16_t>((cx << CHUNK_LOG2) | lx),
        static_cast<uint16_t>((cy << CHUNK_LOG2) | ly),
        static_cast<uint16_t>((cz << CHUNK_LOG2) | lz));
}

}  // namespace cuda_octomap

#undef CUDA_OCTOMAP_HD
